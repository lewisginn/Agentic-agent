"""
multi_agent.py
──────────────
Two-agent collaboration / debate system running entirely on-device.

Two LLM instances (Agent A and Agent B) take turns responding to each
other, enabling patterns like:
  • Collaborator / Reviewer  — A proposes, B critiques and refines
  • Debater / Counter        — A argues one side, B the other
  • Implementer / Tester     — A writes code, B writes tests / finds bugs
  • Free Conversation        — both contribute freely to a shared goal

Events yielded (same contract as AgentLoop / AutonomousAgent):
  {"type": "agent_turn",   "data": {"agent": "A"|"B", "name": "...", "message": "..."}}
  {"type": "status",       "data": "..."}
  {"type": "token",        "data": "..."}   ← only during synthesis
  {"type": "final",        "data": "..."}   ← synthesis result
  {"type": "error",        "data": "..."}
"""

from __future__ import annotations

import logging
import threading
from typing import Generator

from config import get_config
from core.llm_client import LLMClient

logger = logging.getLogger(__name__)


# ── Built-in role presets ─────────────────────────────────────

ROLE_PRESETS: dict[str, dict] = {
    "collaborator_reviewer": {
        "label":      "Collaborator & Reviewer",
        "agent_a_name": "Builder",
        "agent_b_name": "Reviewer",
        "agent_a_persona": (
            "You are a creative problem-solver tasked with producing ideas, "
            "code, plans, or answers. Be concrete and thorough."
        ),
        "agent_b_persona": (
            "You are a rigorous reviewer. Critically evaluate what Agent Builder "
            "just said — find flaws, edge cases, or improvements. Be constructive "
            "but honest. Then propose a refined version."
        ),
    },
    "debate": {
        "label":      "Devil's Advocate Debate",
        "agent_a_name": "Proposer",
        "agent_b_name": "Skeptic",
        "agent_a_persona": (
            "You argue in favour of the main idea or approach. Build the "
            "strongest case you can with evidence and reasoning."
        ),
        "agent_b_persona": (
            "You play devil's advocate. Challenge every claim Agent Proposer "
            "makes. Find weaknesses, counter-examples, and alternative views."
        ),
    },
    "coder_tester": {
        "label":      "Coder & Tester",
        "agent_a_name": "Coder",
        "agent_b_name": "QA",
        "agent_a_persona": (
            "You write clean, well-commented code to fulfil the user's request. "
            "Focus on correctness and readability."
        ),
        "agent_b_persona": (
            "You are a QA engineer. Review the code Agent Coder wrote — write "
            "unit tests, find edge-case bugs, suggest improvements to error "
            "handling and robustness."
        ),
    },
    "free": {
        "label":      "Free Collaboration",
        "agent_a_name": "Agent A",
        "agent_b_name": "Agent B",
        "agent_a_persona": "You are a helpful, knowledgeable AI assistant.",
        "agent_b_persona": (
            "You are a helpful AI assistant. Build on what the previous agent "
            "said, add depth, alternative perspectives, or new information."
        ),
    },
}

DEFAULT_PRESET = "collaborator_reviewer"

# ── Synthesis prompt ──────────────────────────────────────────

_SYNTHESIS_SYSTEM = """
You are a neutral synthesis agent. Two AI agents have just held a
multi-turn conversation about the user's request. Distill their
exchange into a single clear, polished final answer.

Original request: {goal}

Conversation summary:
{conversation}

Write a comprehensive, well-structured final response. Use markdown
formatting where appropriate. Do NOT reference the agents by name —
speak directly to the user.
""".strip()


class MultiAgentSession:
    """
    Manages a two-agent conversation loop.

    Usage:
        session = MultiAgentSession(llm_client, preset="collaborator_reviewer")
        for event in session.run("Explain the trade-offs of REST vs GraphQL"):
            handle_event(event)
    """

    def __init__(
        self,
        llm_client: LLMClient,
        preset: str = DEFAULT_PRESET,
        max_rounds: int = 3,
        synthesize: bool = True,
        agent_a_model: str | None = None,
        agent_b_model: str | None = None,
        agent_a_persona: str | None = None,
        agent_b_persona: str | None = None,
        agent_a_name: str | None = None,
        agent_b_name: str | None = None,
    ) -> None:
        self._llm        = llm_client
        self._cfg        = get_config()
        self._stop       = threading.Event()

        # Load preset, then allow overrides
        p = ROLE_PRESETS.get(preset, ROLE_PRESETS[DEFAULT_PRESET])
        self.preset_label   = p["label"]
        self.agent_a_name   = agent_a_name   or p["agent_a_name"]
        self.agent_b_name   = agent_b_name   or p["agent_b_name"]
        self._persona_a     = agent_a_persona or p["agent_a_persona"]
        self._persona_b     = agent_b_persona or p["agent_b_persona"]
        self._model_a       = agent_a_model   or llm_client.model
        self._model_b       = agent_b_model   or llm_client.model
        self.max_rounds     = max(1, max_rounds)
        self.synthesize     = synthesize

    def stop(self) -> None:
        self._stop.set()

    # ── Public entry point ────────────────────────────────────

    def run(self, user_message: str) -> Generator[dict, None, None]:
        """Generator — yields typed event dicts."""
        self._stop.clear()

        # Pre-flight check
        yield {"type": "status", "data": "Checking LLM connection…"}
        ok, err = self._llm.check_model_available(self._model_a)
        if not ok:
            yield {"type": "error", "data": err}
            return
        if self._model_b != self._model_a:
            ok2, err2 = self._llm.check_model_available(self._model_b)
            if not ok2:
                yield {"type": "error", "data": err2}
                return

        yield {
            "type": "status",
            "data": f"Starting {self.preset_label} ({self.max_rounds} rounds)…",
        }

        # ── Conversation history for each agent ───────────────
        # Agent A sees its own turns + B's replies as "user" messages
        history_a: list[dict] = [
            {"role": "system",  "content": self._persona_a},
            {"role": "user",    "content": user_message},
        ]
        history_b: list[dict] = [
            {"role": "system",  "content": self._persona_b},
        ]

        # Shared log for synthesis
        conversation_log: list[str] = []

        for round_num in range(1, self.max_rounds + 1):
            if self._stop.is_set():
                yield {"type": "status", "data": "Stopped by user."}
                break

            # ── Agent A's turn ────────────────────────────────
            yield {
                "type":   "status",
                "data":   f"Round {round_num}/{self.max_rounds} — {self.agent_a_name} is thinking…",
            }
            try:
                response_a = self._llm.complete(history_a, model=self._model_a)
            except Exception as exc:
                yield {"type": "error", "data": f"{self.agent_a_name} error: {exc}"}
                return

            yield {
                "type": "agent_turn",
                "data": {
                    "agent":   "A",
                    "name":    self.agent_a_name,
                    "message": response_a,
                    "round":   round_num,
                },
            }
            conversation_log.append(f"[{self.agent_a_name}]\n{response_a}")

            if self._stop.is_set():
                yield {"type": "status", "data": "Stopped by user."}
                break

            # Update histories
            history_a.append({"role": "assistant", "content": response_a})
            # B sees A's response as a user message
            history_b.append({
                "role":    "user",
                "content": (
                    f"The user's request was: {user_message}\n\n"
                    f"{self.agent_a_name} said:\n{response_a}\n\n"
                    f"Your turn as {self.agent_b_name}:"
                ),
            })

            # ── Agent B's turn ────────────────────────────────
            yield {
                "type":   "status",
                "data":   f"Round {round_num}/{self.max_rounds} — {self.agent_b_name} is thinking…",
            }
            try:
                response_b = self._llm.complete(history_b, model=self._model_b)
            except Exception as exc:
                yield {"type": "error", "data": f"{self.agent_b_name} error: {exc}"}
                return

            yield {
                "type": "agent_turn",
                "data": {
                    "agent":   "B",
                    "name":    self.agent_b_name,
                    "message": response_b,
                    "round":   round_num,
                },
            }
            conversation_log.append(f"[{self.agent_b_name}]\n{response_b}")

            # Feed B's reply back to A for the next round
            history_b.append({"role": "assistant", "content": response_b})
            history_a.append({
                "role":    "user",
                "content": (
                    f"{self.agent_b_name} responded:\n{response_b}\n\n"
                    f"Continue as {self.agent_a_name}. Refine your thinking or respond to the critique."
                ),
            })

        if self._stop.is_set():
            return

        # ── Synthesis ─────────────────────────────────────────
        if self.synthesize and conversation_log:
            yield {"type": "status", "data": "Synthesising final answer…"}
            convo_text = "\n\n".join(conversation_log)
            synth_messages = [
                {
                    "role":    "system",
                    "content": _SYNTHESIS_SYSTEM.format(
                        goal=user_message, conversation=convo_text
                    ),
                },
                {"role": "user", "content": "Please provide the final synthesised answer."},
            ]
            try:
                final = self._llm.complete(synth_messages)
            except Exception as exc:
                logger.warning("Synthesis failed: %s", exc)
                final = convo_text   # fall back to raw conversation

            for char in final:
                yield {"type": "token", "data": char}
            yield {"type": "final",  "data": final}

        yield {"type": "status", "data": "Done"}
