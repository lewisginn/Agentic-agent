"""
agent_arena.py
──────────────
N-agent conversation arena.  Any number of agents can be loaded from
YAML / JSON files in a configurable folder (default: ./agents/).

Each agent takes a turn in round-robin order, reading the full conversation
history so far.  A moderator/synthesis step is optional at the end.

Agent config file format (YAML or JSON):
  name:        "Researcher"
  icon:        "🔬"
  model:       ""          # leave blank → use default model
  color:       "#4a9eff"   # hex accent for UI
  persona:     "You are a thorough research analyst…"
  role:        "research"  # optional tag
  temperature: 0.5
  max_tokens:  1024

Events yielded:
  {"type": "agents_loaded",  "data": [{"name":…,"icon":…,"color":…}, …]}
  {"type": "arena_turn",     "data": {"name":…,"icon":…,"color":…,"message":…,"round":…}}
  {"type": "status",         "data": "…"}
  {"type": "token",          "data": "…"}   ← synthesis only
  {"type": "final",          "data": "…"}
  {"type": "error",          "data": "…"}
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Generator

import yaml

from config import get_config
from core.llm_client import LLMClient

logger = logging.getLogger(__name__)

# ── Defaults ─────────────────────────────────────────────────

# Project root = the folder that contains core/, gui/, agents/, etc.
# Resolved from this file's location so it never depends on CWD.
PROJECT_ROOT       = Path(__file__).resolve().parent.parent
DEFAULT_AGENTS_DIR = PROJECT_ROOT / "agents"

_SYNTHESIS_SYSTEM = """
You are a neutral moderator summarising a multi-agent discussion.
The topic was: {topic}

Conversation:
{conversation}

Provide a concise, well-structured synthesis of the key insights,
agreements, and unresolved tensions from the discussion.
Use markdown formatting where helpful. Speak directly — no preamble.
""".strip()


# ── Agent definition ──────────────────────────────────────────

class ArenaAgent:
    """Represents one participant in the arena."""

    def __init__(self, cfg: dict, default_model: str) -> None:
        self.name        = cfg.get("name", "Agent")
        self.icon        = cfg.get("icon", "🤖")
        self.color       = cfg.get("color", "#888888")
        self.persona     = cfg.get("persona", "You are a helpful AI assistant.")
        self.role        = cfg.get("role", "free")
        self.model       = cfg.get("model", "").strip() or default_model
        self.temperature = float(cfg.get("temperature", 0.7))
        self.max_tokens  = int(cfg.get("max_tokens", 1024))

    def to_info(self) -> dict:
        return {"name": self.name, "icon": self.icon, "color": self.color, "role": self.role}


# ── Arena engine ──────────────────────────────────────────────

class AgentArena:
    """
    Manages an N-agent conversation arena.

    Usage:
        arena = AgentArena(llm_client)
        arena.load_agents()                    # reads ./agents/*.yaml|json
        for event in arena.run("Design an AI agent framework"):
            handle_event(event)
    """

    def __init__(
        self,
        llm_client: LLMClient,
        agents_dir: Path | str | None = None,
        max_rounds: int = 3,
        synthesize: bool = True,
        speaking_order: str = "round_robin",   # "round_robin" | "random"
    ) -> None:
        self._llm          = llm_client
        self._cfg          = get_config()
        self._agents_dir   = Path(agents_dir) if agents_dir else DEFAULT_AGENTS_DIR
        self._max_rounds   = max(1, max_rounds)
        self._synthesize   = synthesize
        self._order        = speaking_order
        self._agents: list[ArenaAgent] = []
        self._stop         = threading.Event()

    # ── Agent management ─────────────────────────────────────

    def load_agents(self, paths: list[Path] | None = None) -> list[ArenaAgent]:
        """
        Load agents from YAML/JSON files.
        If paths is None, scans self._agents_dir for *.yaml and *.json.
        Returns the loaded agent list.
        """
        if paths is None:
            paths = sorted(
                list(self._agents_dir.glob("*.yaml")) +
                list(self._agents_dir.glob("*.yml")) +
                list(self._agents_dir.glob("*.json"))
            )

        default_model = self._llm.model
        loaded: list[ArenaAgent] = []
        for p in paths:
            try:
                text = p.read_text(encoding="utf-8")
                if p.suffix in (".yaml", ".yml"):
                    cfg = yaml.safe_load(text)
                else:
                    cfg = json.loads(text)
                if cfg and isinstance(cfg, dict):
                    loaded.append(ArenaAgent(cfg, default_model))
                    logger.debug("Loaded arena agent: %s from %s", cfg.get("name"), p.name)
            except Exception as exc:
                logger.warning("Could not load agent from %s: %s", p, exc)

        self._agents = loaded
        return loaded

    def get_agents_dir(self) -> Path:
        return self._agents_dir

    def set_agents(self, agents: list[ArenaAgent]) -> None:
        """Directly set the agent list (e.g. from GUI selection)."""
        self._agents = agents

    def stop(self) -> None:
        self._stop.set()

    # ── Main run loop ─────────────────────────────────────────

    def run(self, topic: str) -> Generator[dict, None, None]:
        """
        Generator — yields typed event dicts.
        Agents take turns in round-robin order for self._max_rounds rounds.
        """
        self._stop.clear()

        if not self._agents:
            yield {"type": "error", "data": "No agents loaded. Add .yaml files to the agents/ folder."}
            return

        # Pre-flight check
        yield {"type": "status", "data": "Checking LLM connection…"}
        ok, err = self._llm.check_model_available()
        if not ok:
            yield {"type": "error", "data": err}
            return

        # Announce who is participating
        yield {
            "type": "agents_loaded",
            "data": [a.to_info() for a in self._agents],
        }

        yield {
            "type": "status",
            "data": f"Arena starting: {len(self._agents)} agents × {self._max_rounds} rounds",
        }

        # Shared conversation log (used for context injection)
        # Each entry: {"name": str, "content": str}
        conversation: list[dict] = []
        log_for_synthesis: list[str] = []

        for round_num in range(1, self._max_rounds + 1):
            if self._stop.is_set():
                yield {"type": "status", "data": "Stopped by user."}
                return

            yield {"type": "status", "data": f"Round {round_num}/{self._max_rounds}…"}

            agent_list = self._agents  # round-robin by default
            # "random" order: shuffle each round
            if self._order == "random":
                import random
                agent_list = list(self._agents)
                random.shuffle(agent_list)

            for agent in agent_list:
                if self._stop.is_set():
                    yield {"type": "status", "data": "Stopped by user."}
                    return

                yield {
                    "type": "status",
                    "data": f"Round {round_num} — {agent.icon} {agent.name} is thinking…",
                }

                # Build message history for this agent
                messages = self._build_messages(agent, topic, conversation, round_num)

                try:
                    response = self._llm.complete(
                        messages,
                        model=agent.model,
                        temperature=agent.temperature,
                        num_predict=agent.max_tokens,
                    )
                except Exception as exc:
                    err_msg = f"{agent.name} error: {exc}"
                    yield {"type": "error", "data": err_msg}
                    response = f"[{agent.name} encountered an error and could not respond]"

                # Record in shared conversation
                conversation.append({"name": agent.name, "content": response})
                log_for_synthesis.append(f"[{agent.icon} {agent.name}]\n{response}")

                yield {
                    "type": "arena_turn",
                    "data": {
                        "name":    agent.name,
                        "icon":    agent.icon,
                        "color":   agent.color,
                        "message": response,
                        "round":   round_num,
                    },
                }

        # ── Synthesis ─────────────────────────────────────────
        if self._synthesize and log_for_synthesis:
            yield {"type": "status", "data": "Moderator synthesising…"}
            convo_text = "\n\n".join(log_for_synthesis)
            synth_msgs = [
                {
                    "role": "system",
                    "content": _SYNTHESIS_SYSTEM.format(
                        topic=topic, conversation=convo_text
                    ),
                },
                {"role": "user", "content": "Please provide the synthesis."},
            ]
            try:
                final = self._llm.complete(synth_msgs)
            except Exception as exc:
                logger.warning("Arena synthesis failed: %s", exc)
                final = convo_text

            for char in final:
                yield {"type": "token", "data": char}
            yield {"type": "final", "data": final}

        yield {"type": "status", "data": "Arena complete."}

    # ── Private helpers ───────────────────────────────────────

    def _build_messages(
        self,
        agent: ArenaAgent,
        topic: str,
        conversation: list[dict],
        round_num: int,
    ) -> list[dict]:
        """Build the messages array for one agent's turn."""
        # System: agent's persona
        system = agent.persona.strip()

        # Inject the conversation so far as context
        if conversation:
            convo_lines = "\n".join(
                f"[{e['name']}]: {e['content'][:600]}"
                for e in conversation
            )
            system += (
                f"\n\n── Conversation so far (Round {round_num}) ──\n"
                f"{convo_lines}\n"
                "────────────────────────────────────────────\n"
                "Continue the discussion. Build on what has been said."
            )
        else:
            system += (
                "\n\nYou are the first to speak. Start the discussion "
                "with your perspective."
            )

        return [
            {"role": "system", "content": system},
            {"role": "user",   "content": f"Topic: {topic}\n\nYour turn as {agent.name}:"},
        ]
