"""
tool_registry.py
────────────────
Plugin-style tool registry.  Tools are registered via the @tool decorator
or by calling registry.register().  Any Python module can add tools without
modifying the registry itself — just import and decorate.

Each registered tool has:
  name         — snake_case identifier the LLM uses in JSON
  description  — natural-language description for the system prompt
  parameters   — JSON-Schema-style dict describing accepted args
  func         — callable(args: dict) → str
"""

from __future__ import annotations

import json
import logging
import traceback
from typing import Any, Callable

logger = logging.getLogger(__name__)


# ── Data class ────────────────────────────────────────────────

class ToolDefinition:
    __slots__ = ("name", "description", "parameters", "func", "enabled")

    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict,
        func: Callable[[dict], str],
        enabled: bool = True,
    ) -> None:
        self.name        = name
        self.description = description
        self.parameters  = parameters
        self.func        = func
        self.enabled     = enabled


# ── Global singleton registry ─────────────────────────────────

class ToolRegistry:
    """Central store for all agent tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict,
        func: Callable[[dict], str],
        enabled: bool = True,
    ) -> None:
        if name in self._tools:
            logger.debug("Tool '%s' overridden.", name)
        self._tools[name] = ToolDefinition(name, description, parameters, func, enabled)
        logger.debug("Tool registered: %s", name)

    def enable(self, name: str) -> None:
        if name in self._tools:
            self._tools[name].enabled = True

    def disable(self, name: str) -> None:
        if name in self._tools:
            self._tools[name].enabled = False

    def invoke(self, name: str, args: dict) -> str:
        """
        Call a tool by name with the given args dict.
        Always returns a string (even on error) for the LLM to observe.
        """
        if name not in self._tools:
            return f"[ToolError] Unknown tool: '{name}'. Available: {list(self._tools.keys())}"
        tool_def = self._tools[name]
        if not tool_def.enabled:
            return f"[ToolError] Tool '{name}' is currently disabled."
        try:
            logger.info("Invoking tool '%s' with args: %s", name, args)
            result = tool_def.func(args)
            return str(result)
        except Exception as exc:
            tb = traceback.format_exc()
            logger.error("Tool '%s' raised exception: %s\n%s", name, exc, tb)
            return f"[ToolError] Tool '{name}' failed: {exc}"

    def describe_tools(self) -> str:
        """
        Returns a formatted string listing all enabled tools for the system prompt.
        """
        if not self._tools:
            return "(No tools available)"
        lines = []
        for t in self._tools.values():
            if not t.enabled:
                continue
            params_str = json.dumps(t.parameters, indent=2)
            lines.append(
                f"Tool: {t.name}\n"
                f"Description: {t.description}\n"
                f"Parameters (JSON Schema):\n{params_str}"
            )
        return "\n\n".join(lines)

    def list_tools(self) -> list[dict]:
        """Return tool metadata as a list of dicts (for settings UI)."""
        return [
            {
                "name":        t.name,
                "description": t.description,
                "enabled":     t.enabled,
            }
            for t in self._tools.values()
        ]

    def __len__(self) -> int:
        return len(self._tools)


# ── @tool decorator helper ────────────────────────────────────

_global_registry = ToolRegistry()


def tool(
    name: str,
    description: str,
    parameters: dict,
    registry: ToolRegistry | None = None,
    enabled: bool = True,
):
    """
    Decorator to register a function as an agent tool.

    Example:
        @tool(
            name="get_time",
            description="Returns the current local time.",
            parameters={"type": "object", "properties": {}, "required": []},
        )
        def get_time(args: dict) -> str:
            import datetime
            return str(datetime.datetime.now())
    """
    def decorator(func: Callable[[dict], str]) -> Callable[[dict], str]:
        target = registry or _global_registry
        target.register(name, description, parameters, func, enabled)
        return func
    return decorator


def get_global_registry() -> ToolRegistry:
    return _global_registry
