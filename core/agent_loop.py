"""
agent_loop.py
─────────────
Implements the ReAct (Reason + Act) agent loop.

The loop prompts the local LLM to:
  1. THINK  — reason about the user's request
  2. ACT    — call a registered tool (or skip if no tool needed)
  3. OBSERVE — receive the tool result
  4. Repeat until a FINAL ANSWER is produced

JSON Tool-Call Format expected from the LLM:
──────────────────────────────────────────────
{
  "thought": "I need to read the file to answer this.",
  "action":  "file_read",
  "action_input": {"path": "C:/Users/Lewis/notes.txt"}
}

Or, to give a final answer:
{
  "thought": "I now have enough information.",
  "action":  "final_answer",
  "action_input": {"answer": "Here is what I found: ..."}
}
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Callable, Generator

from config import get_config
from core.llm_client import LLMClient
from core.memory import ConversationMemory
from core.tools.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)

# ── System / ReAct Prompt ─────────────────────────────────────

_REACT_SYSTEM_TEMPLATE = """
{persona}

You are equipped with the following tools:
{tool_descriptions}

RESPONSE FORMAT (VERY IMPORTANT):
You must ALWAYS respond with a single valid JSON object — nothing else before or after it.

If you need to use a tool:
{{
  "thought": "<your reasoning>",
  "action": "<tool_name>",
  "action_input": {{ ... tool-specific args ... }}
}}

If you have enough information to answer directly (no tool needed):
{{
  "thought": "<your reasoning>",
  "action": "final_answer",
  "action_input": {{ "answer": "<your full response to the user>" }}
}}

Rules:
- Never hallucinate tool names. Only use tools from the list above.
- "thought" must always be present and non-empty.
- If a tool returns an error, adjust your approach and try again.
- Do NOT break out of JSON format for any reason.
- Max iterations: {max_iterations}

Relevant context from the knowledge base:
{rag_context}
""".strip()


# ── Status Strings ────────────────────────────────────────────

STATUS_THINKING   = "Agent is thinking…"
STATUS_CALLING    = "Calling tool: {tool}"
STATUS_OBSERVING  = "Processing tool result…"
STATUS_ANSWERING  = "Composing answer…"
STATUS_DONE       = "Done"
STATUS_ERROR      = "Error: {msg}"


class AgentLoop:
    """
    Orchestrates the full ReAct loop for a single user turn.

    Usage:
        loop = AgentLoop(tool_registry, llm_client, memory)
        for event in loop.run("What files are on my Desktop?"):
            if event["type"] == "token":
                print(event["data"], end="")
            elif event["type"] == "status":
                update_status_bar(event["data"])
    """

    def __init__(
        self,
        tool_registry: ToolRegistry,
        llm_client: LLMClient,
        memory: ConversationMemory,
        rag_retriever=None,
        system_override: str | None = None,
    ) -> None:
        self._tools           = tool_registry
        self._llm             = llm_client
        self._memory          = memory
        self._rag             = rag_retriever
        self._cfg             = get_config()
        self._running         = threading.Event()
        self._system_override = system_override   # prepended to system prompt when set

    def stop(self) -> None:
        """Signal the running loop to halt after the current iteration."""
        self._running.set()

    def run(
        self,
        user_message: str,
        on_status: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> Generator[dict, None, None]:
        """
        Generator that drives the ReAct loop for one user turn.

        Yields event dicts:
          {"type": "status",       "data": "<string>"}
          {"type": "thought",      "data": "<string>"}
          {"type": "tool_call",    "data": {"name": ..., "input": ...}}
          {"type": "tool_result",  "data": {"name": ..., "output": ...}}
          {"type": "token",        "data": "<string>"}   ← streaming final answer
          {"type": "final",        "data": "<full answer string>"}
          {"type": "error",        "data": "<string>"}
        """
        self._running.clear()
        max_iter  = self._cfg.get("agent.max_react_iterations", 10)
        enable_rag = self._cfg.get("agent.enable_rag", True)

        # ── Pre-flight: verify Ollama + model ─────────────────
        yield {"type": "status", "data": "Checking LLM…"}
        ok, err_msg = self._llm.check_model_available()
        if not ok:
            yield {"type": "error",  "data": err_msg}
            yield {"type": "status", "data": "Error"}
            return

        # ── RAG retrieval ─────────────────────────────────────
        rag_context = ""
        if enable_rag and self._rag:
            yield {"type": "status", "data": "Searching knowledge base…"}
            try:
                docs = self._rag.retrieve(user_message)
                if docs:
                    rag_context = "\n\n".join(
                        f"[Source: {d.get('source', 'unknown')}]\n{d['content']}"
                        for d in docs
                    )
            except Exception as exc:
                logger.warning("RAG retrieval failed: %s", exc)

        # ── Build system prompt ───────────────────────────────
        persona       = self._cfg.get("agent.persona", "You are a helpful assistant.")
        tool_descs    = self._tools.describe_tools()
        system_prompt = _REACT_SYSTEM_TEMPLATE.format(
            persona=persona,
            tool_descriptions=tool_descs,
            rag_context=rag_context or "No relevant documents found.",
            max_iterations=max_iter,
        )
        # Workspace / caller-provided context injected at the top
        if self._system_override:
            system_prompt = self._system_override.strip() + "\n\n---\n\n" + system_prompt

        # Inject the new system prompt at the top of history
        messages = [{"role": "system", "content": system_prompt}]
        messages += self._memory.get_history()
        messages.append({"role": "user", "content": user_message})

        # Accumulate the final answer for memory persistence
        final_answer = ""
        iteration    = 0

        # ── ReAct loop ────────────────────────────────────────
        while iteration < max_iter and not self._running.is_set():
            iteration += 1
            yield {"type": "status", "data": STATUS_THINKING}

            # Collect full LLM response (not streamed — we need to parse JSON)
            try:
                raw_response = self._llm.complete(messages)
            except Exception as exc:
                yield {"type": "error",  "data": str(exc)}
                yield {"type": "status", "data": STATUS_ERROR.format(msg=str(exc))}
                return

            # ── Parse JSON from LLM output ────────────────────
            parsed = _extract_json(raw_response)
            if parsed is None:
                # LLM broke format — treat entire output as final answer
                logger.warning("LLM produced non-JSON output; treating as final answer.")
                final_answer = raw_response
                yield {"type": "final",  "data": final_answer}
                yield {"type": "status", "data": STATUS_DONE}
                break

            thought = parsed.get("thought", "")
            action  = parsed.get("action", "final_answer")
            a_input = parsed.get("action_input", {})

            yield {"type": "thought", "data": thought}

            # ── Final answer ──────────────────────────────────
            if action == "final_answer":
                final_answer = a_input.get("answer", raw_response)
                yield {"type": "status", "data": STATUS_ANSWERING}
                # Stream the final answer token-by-token for UI smoothness
                for char in final_answer:
                    yield {"type": "token", "data": char}
                yield {"type": "final",  "data": final_answer}
                yield {"type": "status", "data": STATUS_DONE}
                break

            # ── Tool call ─────────────────────────────────────
            yield {
                "type": "tool_call",
                "data": {"name": action, "input": a_input},
            }
            yield {"type": "status", "data": STATUS_CALLING.format(tool=action)}

            tool_result = self._tools.invoke(action, a_input)

            yield {
                "type": "tool_result",
                "data": {"name": action, "output": tool_result},
            }
            yield {"type": "status", "data": STATUS_OBSERVING}

            # Append tool exchange to messages for next iteration
            messages.append({"role": "assistant", "content": raw_response})
            messages.append({
                "role": "user",
                "content": f"Tool `{action}` returned:\n{tool_result}",
            })

        else:
            # Max iterations hit without final answer
            msg = f"Reached maximum {max_iter} iterations without a final answer."
            yield {"type": "error",  "data": msg}
            yield {"type": "status", "data": STATUS_ERROR.format(msg="Max iterations reached")}

        # ── Persist to memory ─────────────────────────────────
        if final_answer:
            self._memory.add("user",      user_message)
            self._memory.add("assistant", final_answer)


# ── Helpers ───────────────────────────────────────────────────

def _extract_json(text: str) -> dict | None:
    """
    Extract the first valid JSON object from an LLM response.
    Handles cases where the LLM wraps JSON in markdown code blocks.
    """
    # Strip markdown fences
    text = re.sub(r"```(?:json)?\s*", "", text).strip()
    text = re.sub(r"```\s*$", "", text).strip()

    # Try the whole string first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Find the first {...} block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return None
