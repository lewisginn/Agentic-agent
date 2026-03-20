"""
autonomous_mode.py
──────────────────
Enhanced agent that runs fully autonomously for multi-step goals.

Flow:
  1. PLAN     — LLM breaks the goal into ordered sub-tasks (JSON plan)
  2. EXECUTE  — each sub-task is run through a focused ReAct mini-loop
  3. REPORT   — final synthesis delivered to the user

Events yielded (same contract as AgentLoop.run):
  {"type": "plan",        "data": [{"id":1, "task":"...", "status":"pending"}, ...]}
  {"type": "plan_step",   "data": {"id":1, "status":"running"|"done"|"failed"}}
  {"type": "status",      "data": "..."}
  {"type": "thought",     "data": "..."}
  {"type": "tool_call",   "data": {"name":..., "input":...}}
  {"type": "tool_result", "data": {"name":..., "output":...}}
  {"type": "token",       "data": "..."}
  {"type": "final",       "data": "..."}
  {"type": "error",       "data": "..."}
"""

from __future__ import annotations

import json
import logging
import re
import threading
from typing import Generator

from config import get_config
from core.llm_client import LLMClient
from core.memory import ConversationMemory
from core.tools.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)

# ── Planning prompt ───────────────────────────────────────────

_PLAN_SYSTEM = """
You are a task planner.  Given a user's goal, break it into clear, ordered
sub-tasks that can be executed one by one.

IMPORTANT: Respond with ONLY a valid JSON object — nothing else.

Format:
{
  "goal_summary": "<one-sentence summary of what the user wants>",
  "steps": [
    {"id": 1, "task": "<concrete action to take>"},
    {"id": 2, "task": "<concrete action to take>"},
    ...
  ]
}

Rules:
- Each step should be specific enough to execute independently.
- Maximum 8 steps.  Combine trivial sub-steps into one.
- If the goal is simple (1-2 steps), still use the JSON format.
- Do not include steps the user has already done.
""".strip()

# ── Execution prompt ──────────────────────────────────────────

_EXEC_SYSTEM = """
{persona}

You are executing step {step_id} of {total_steps} in an autonomous task plan.

Goal: {goal_summary}
Current step: {step_task}
Previous steps summary:
{context}

You have these tools available:
{tool_descriptions}

RESPONSE FORMAT — respond with a single valid JSON object:

If you need to use a tool:
{{
  "thought": "<reasoning>",
  "action": "<tool_name>",
  "action_input": {{...}}
}}

If this step is complete:
{{
  "thought": "<reasoning>",
  "action": "step_complete",
  "action_input": {{
    "result": "<concise summary of what was accomplished in this step>"
  }}
}}

Rules:
- Only mark step_complete when the step's objective is clearly achieved.
- If a tool fails, try an alternative approach before giving up.
- Keep results concise — they feed into the next step's context.
""".strip()

# ── Report synthesis prompt ───────────────────────────────────

_REPORT_SYSTEM = """
{persona}

You just completed a multi-step autonomous task.  Synthesize the results into
a clear, helpful response for the user.

Goal: {goal_summary}
Completed steps and results:
{step_results}

Write a comprehensive final response.  Use markdown for structure where helpful.
Respond ONLY with your final answer — no JSON, no preamble.
""".strip()


class AutonomousAgent:
    """
    Autonomous multi-step task executor.

    Usage:
        agent = AutonomousAgent(tools, llm, memory)
        for event in agent.run("Research Python web frameworks and write a comparison"):
            handle_event(event)
    """

    def __init__(
        self,
        tool_registry: ToolRegistry,
        llm_client: LLMClient,
        memory: ConversationMemory,
        rag_retriever=None,
    ) -> None:
        self._tools  = tool_registry
        self._llm    = llm_client
        self._memory = memory
        self._rag    = rag_retriever
        self._cfg    = get_config()
        self._stop   = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    # ── Public entry point ────────────────────────────────────

    def run(
        self, user_message: str
    ) -> Generator[dict, None, None]:
        """Main generator — yields typed event dicts."""
        self._stop.clear()
        cfg      = self._cfg
        persona  = cfg.get("agent.persona", "You are a helpful AI assistant.")
        max_iter = cfg.get("agent.autonomous_step_iterations", 6)

        # ── RAG context ───────────────────────────────────────
        rag_context = ""
        if cfg.get("agent.enable_rag", True) and self._rag:
            yield {"type": "status", "data": "Searching knowledge base…"}
            try:
                docs = self._rag.retrieve(user_message)
                if docs:
                    rag_context = "\n".join(
                        f"[{d.get('source','?')}]: {d['content'][:400]}"
                        for d in docs[:3]
                    )
            except Exception as exc:
                logger.warning("RAG failed: %s", exc)

        # ── Pre-flight: verify Ollama + model are ready ───────
        yield {"type": "status", "data": "Checking LLM connection…"}
        ok, err_msg = self._llm.check_model_available()
        if not ok:
            yield {"type": "error", "data": err_msg}
            return

        # ── Step 1: Generate the plan ─────────────────────────
        yield {"type": "status", "data": "Planning…"}
        plan_messages = [
            {"role": "system",  "content": _PLAN_SYSTEM},
            {"role": "user",    "content": user_message},
        ]
        if rag_context:
            plan_messages[0]["content"] += (
                f"\n\nRelevant context:\n{rag_context}"
            )

        try:
            raw_plan = self._llm.complete(plan_messages)
        except Exception as exc:
            yield {"type": "error", "data": f"Planning failed: {exc}"}
            return

        plan_data = _parse_plan(raw_plan)
        if plan_data is None:
            # Fall back to single-step if planning fails
            plan_data = {
                "goal_summary": user_message[:120],
                "steps": [{"id": 1, "task": user_message}],
            }

        goal_summary = plan_data.get("goal_summary", user_message[:120])
        steps        = plan_data.get("steps", [])
        total_steps  = len(steps)

        # Emit the plan so the GUI can display it
        yield {
            "type": "plan",
            "data": [
                {"id": s["id"], "task": s["task"], "status": "pending"}
                for s in steps
            ],
        }

        # ── Step 2: Execute each sub-task ─────────────────────
        step_results: list[dict] = []   # {"id", "task", "result"}

        for step in steps:
            if self._stop.is_set():
                yield {"type": "status", "data": "Stopped by user."}
                break

            step_id   = step["id"]
            step_task = step["task"]

            yield {"type": "plan_step",  "data": {"id": step_id, "status": "running"}}
            yield {"type": "status",     "data": f"Step {step_id}/{total_steps}: {step_task[:60]}"}

            # Build context from previous results
            ctx_lines = [
                f"Step {r['id']} ({r['task']}): {r['result']}"
                for r in step_results
            ]
            context_str = "\n".join(ctx_lines) if ctx_lines else "None yet."

            # Build messages for this step's mini-loop
            system_prompt = _EXEC_SYSTEM.format(
                persona=persona,
                step_id=step_id,
                total_steps=total_steps,
                goal_summary=goal_summary,
                step_task=step_task,
                context=context_str,
                tool_descriptions=self._tools.describe_tools(),
            )

            messages = [{"role": "system", "content": system_prompt}]

            step_result = f"Step {step_id} not completed."
            step_ok     = False

            for iteration in range(max_iter):
                if self._stop.is_set():
                    break

                try:
                    raw = self._llm.complete(messages)
                except Exception as exc:
                    yield {"type": "error", "data": f"Step {step_id} LLM error: {exc}"}
                    break

                parsed = _extract_json(raw)
                if parsed is None:
                    step_result = raw[:500]
                    step_ok = True
                    break

                thought = parsed.get("thought", "")
                action  = parsed.get("action", "step_complete")
                a_input = parsed.get("action_input", {})

                if thought:
                    yield {"type": "thought", "data": f"[Step {step_id}] {thought}"}

                if action == "step_complete":
                    step_result = a_input.get("result", "Done.")
                    step_ok     = True
                    break

                # Tool call
                yield {"type": "tool_call",   "data": {"name": action, "input": a_input}}
                yield {"type": "status",       "data": f"Using tool: {action}…"}
                tool_out = self._tools.invoke(action, a_input)
                yield {"type": "tool_result",  "data": {"name": action, "output": tool_out}}

                messages.append({"role": "assistant", "content": raw})
                messages.append({
                    "role": "user",
                    "content": f"Tool `{action}` returned:\n{tool_out}\n\nContinue step {step_id}.",
                })

            status = "done" if step_ok else "failed"
            yield {"type": "plan_step", "data": {"id": step_id, "status": status}}
            step_results.append({
                "id":     step_id,
                "task":   step_task,
                "result": step_result,
            })

        # ── Step 3: Synthesise final report ───────────────────
        yield {"type": "status", "data": "Synthesising final report…"}

        results_text = "\n".join(
            f"Step {r['id']} — {r['task']}\nResult: {r['result']}"
            for r in step_results
        )

        report_messages = [
            {
                "role": "system",
                "content": _REPORT_SYSTEM.format(
                    persona=persona,
                    goal_summary=goal_summary,
                    step_results=results_text,
                ),
            },
            {"role": "user", "content": "Please provide the final report."},
        ]

        try:
            final_answer = self._llm.complete(report_messages)
        except Exception as exc:
            final_answer = f"Task completed. Summary:\n{results_text}"
            logger.warning("Report synthesis failed: %s", exc)

        for char in final_answer:
            yield {"type": "token", "data": char}

        yield {"type": "final",  "data": final_answer}
        yield {"type": "status", "data": "Done"}

        # Persist to memory
        self._memory.add("user",      user_message)
        self._memory.add("assistant", final_answer)


# ── Helpers ───────────────────────────────────────────────────

def _parse_plan(text: str) -> dict | None:
    text = re.sub(r"```(?:json)?\s*", "", text).strip()
    text = re.sub(r"```\s*$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return None


def _extract_json(text: str) -> dict | None:
    text = re.sub(r"```(?:json)?\s*", "", text).strip()
    text = re.sub(r"```\s*$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return None
