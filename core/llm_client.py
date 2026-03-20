"""
llm_client.py
─────────────
Unified async LLM client that abstracts Ollama, LM Studio, Anthropic Claude,
and any OpenAI-compatible backend behind a single interface.

Supported providers (set llm.provider in config.yaml):
  • "ollama"         — local Ollama server (default)
  • "lmstudio"       — LM Studio or any OpenAI-compat server
  • "openai_compat"  — OpenAI-compat server
  • "anthropic"      — Anthropic Claude API (requires llm.api_key)

Supports:
  • Streaming token-by-token callbacks
  • Synchronous completions
  • Model listing / health-check
  • Automatic fallback to secondary model
"""

from __future__ import annotations

import json
import logging
import time
from typing import Callable, Generator, Iterator

import httpx
import requests

from config import get_config

logger = logging.getLogger(__name__)


# ── Exceptions ────────────────────────────────────────────────

class LLMConnectionError(RuntimeError):
    """Raised when the local LLM backend is unreachable."""


class LLMResponseError(RuntimeError):
    """Raised when the LLM returns an unexpected response."""


# ── Main Client ───────────────────────────────────────────────

class LLMClient:
    """
    Unified wrapper around local LLM providers.

    Usage:
        client = LLMClient()
        for chunk in client.stream("Tell me about Python"):
            print(chunk, end="", flush=True)
    """

    def __init__(self) -> None:
        self._cfg = get_config()
        self._refresh_settings()
        self._cfg.on_change("llm.model",    lambda *_: self._refresh_settings())
        self._cfg.on_change("llm.base_url", lambda *_: self._refresh_settings())
        self._cfg.on_change("llm.provider", lambda *_: self._refresh_settings())

    def _refresh_settings(self) -> None:
        self.provider   = self._cfg.get("llm.provider", "ollama")
        self.base_url   = self._cfg.get("llm.base_url", "http://localhost:11434").rstrip("/")
        self.model      = self._cfg.get("llm.model", "llama3:8b")
        self.api_key    = self._cfg.get("llm.api_key", "")
        self.timeout    = self._cfg.get("llm.timeout", 120)
        self.stream_cfg = self._cfg.get("llm.stream", True)
        self._gen_params = {
            "temperature":    self._cfg.get("llm.temperature", 0.7),
            "top_p":          self._cfg.get("llm.top_p", 0.9),
            "top_k":          self._cfg.get("llm.top_k", 40),
            "num_predict":    self._cfg.get("llm.max_tokens", 4096),
            "repeat_penalty": self._cfg.get("llm.repeat_penalty", 1.1),
        }

    # ── Health ────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Ping the local backend to confirm it's running."""
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def list_models(self) -> list[str]:
        """Return models currently available in Ollama / LM Studio."""
        try:
            if self.provider in ("ollama",):
                r = requests.get(f"{self.base_url}/api/tags", timeout=10)
                r.raise_for_status()
                data = r.json()
                return [m["name"] for m in data.get("models", [])]
            else:
                # OpenAI-compat endpoint (LM Studio, etc.)
                r = requests.get(
                    f"{self.base_url}/v1/models",
                    headers=self._auth_headers(),
                    timeout=10,
                )
                r.raise_for_status()
                return [m["id"] for m in r.json().get("data", [])]
        except Exception as exc:
            logger.warning("Could not list models: %s", exc)
            return []

    # ── Core Generation ───────────────────────────────────────

    def complete(
        self,
        messages: list[dict],
        model: str | None = None,
        **kwargs,
    ) -> str:
        """
        Blocking chat completion. Returns the full response string.

        messages format: [{"role": "user"|"assistant"|"system", "content": "..."}]
        """
        chunks = list(self.stream(messages, model=model, **kwargs))
        return "".join(chunks)

    def stream(
        self,
        messages: list[dict],
        model: str | None = None,
        on_status: Callable[[str], None] | None = None,
        **kwargs,
    ) -> Generator[str, None, None]:
        """
        Streaming chat completion. Yields string chunks as they arrive.

        Args:
            messages:  Chat history in OpenAI format.
            model:     Override the configured model.
            on_status: Callback for status strings (e.g. "Generating…").
        """
        active_model = model or self.model
        if on_status:
            on_status(f"Generating with {active_model}…")

        if self.provider == "ollama":
            yield from self._stream_ollama(messages, active_model, **kwargs)
        elif self.provider == "anthropic":
            yield from self._stream_anthropic(messages, active_model, **kwargs)
        else:
            yield from self._stream_openai_compat(messages, active_model, **kwargs)

    # ── Ollama Backend ────────────────────────────────────────

    def check_model_available(self, model: str | None = None) -> tuple[bool, str]:
        """
        Check the backend is reachable and the model exists.
        Returns (ok: bool, error_message: str).
        """
        # Anthropic: just check the API key + package
        if self.provider == "anthropic":
            if not self.is_anthropic_available():
                return False, (
                    "Anthropic provider selected but either the 'anthropic' package "
                    "is not installed or no API key is set.\n"
                    "Run: pip install anthropic\n"
                    "Then set your API key in Settings → LLM → API Key."
                )
            return True, ""

        # Ollama / OpenAI-compat: ping the server
        active_model = model or self.model
        if not self.is_available():
            return False, (
                f"Ollama is not running at {self.base_url}.\n"
                "Start it with:  ollama serve"
            )
        if self.provider != "ollama":
            return True, ""   # OpenAI-compat: can't enumerate models easily

        available = self.list_models()
        if active_model not in available:
            hint = f"  ollama pull {active_model}"
            if available:
                hint += f"\n\nModels already pulled: {', '.join(available)}"
                hint += "\n\nChange the model in Settings → LLM to one of the above."
            return False, (
                f"Model '{active_model}' is not pulled in Ollama.\n"
                f"Pull it with:\n{hint}"
            )
        return True, ""

    def _stream_ollama(
        self, messages: list[dict], model: str, **kwargs
    ) -> Generator[str, None, None]:
        """Stream via Ollama's native /api/chat endpoint."""
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {**self._gen_params, **kwargs},
        }
        try:
            with requests.post(url, json=payload, stream=True, timeout=self.timeout) as resp:
                # Parse Ollama's error body before raising for 4xx
                if resp.status_code == 404:
                    try:
                        err_body = resp.json()
                        err_msg  = err_body.get("error", "")
                    except Exception:
                        err_msg = resp.text[:200]
                    if "not found" in err_msg.lower() or "model" in err_msg.lower():
                        available = self.list_models()
                        hint = ""
                        if available:
                            hint = f"\n\nModels available in Ollama: {', '.join(available)}\nChange model in Settings → LLM."
                        raise LLMResponseError(
                            f"Model '{model}' not found in Ollama.\n"
                            f"Pull it with:  ollama pull {model}{hint}"
                        )
                    raise LLMResponseError(
                        f"Ollama 404 at {url}. Is Ollama up to date? "
                        f"Detail: {err_msg or resp.text[:200]}"
                    )
                resp.raise_for_status()
                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    try:
                        data = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue
                    content = data.get("message", {}).get("content", "")
                    if content:
                        yield content
                    if data.get("done", False):
                        break
        except requests.ConnectionError:
            raise LLMConnectionError(
                f"Cannot reach Ollama at {self.base_url}. "
                "Is Ollama running? Start it with:  ollama serve"
            )
        except (LLMConnectionError, LLMResponseError):
            raise
        except requests.RequestException as exc:
            raise LLMResponseError(f"Ollama request failed: {exc}") from exc

    # ── OpenAI-Compatible Backend (LM Studio, etc.) ───────────

    def _stream_openai_compat(
        self, messages: list[dict], model: str, **kwargs
    ) -> Generator[str, None, None]:
        """Stream via OpenAI-compatible /v1/chat/completions endpoint."""
        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": self._gen_params["temperature"],
            "top_p":       self._gen_params["top_p"],
            "max_tokens":  self._gen_params["num_predict"],
        }
        headers = {"Content-Type": "application/json", **self._auth_headers()}
        try:
            with requests.post(
                url, json=payload, headers=headers, stream=True, timeout=self.timeout
            ) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines():
                    if not raw_line or raw_line == b"data: [DONE]":
                        continue
                    line = raw_line.decode("utf-8")
                    if line.startswith("data: "):
                        line = line[6:]
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    delta = data.get("choices", [{}])[0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        yield content
        except requests.ConnectionError:
            raise LLMConnectionError(
                f"Cannot reach LLM backend at {self.base_url}. "
                "Is LM Studio running with the local server enabled?"
            )
        except requests.RequestException as exc:
            raise LLMResponseError(f"LLM request failed: {exc}") from exc

    # ── Anthropic Claude Backend ──────────────────────────────

    def _stream_anthropic(
        self, messages: list[dict], model: str, **kwargs
    ) -> Generator[str, None, None]:
        """Stream via Anthropic Messages API."""
        try:
            import anthropic as _anthropic
        except ImportError:
            raise LLMResponseError(
                "anthropic package not installed.\n"
                "Run: pip install anthropic"
            )

        if not self.api_key:
            raise LLMResponseError(
                "Anthropic API key not set.\n"
                "Add it in Settings → LLM → API Key, or set ANTHROPIC_API_KEY "
                "in your environment."
            )

        # Separate system prompt from conversation messages (Anthropic API format)
        system_prompt = ""
        chat_messages: list[dict] = []
        for msg in messages:
            if msg["role"] == "system":
                system_prompt = msg["content"]
            else:
                chat_messages.append({"role": msg["role"], "content": msg["content"]})

        # Ensure at least one message
        if not chat_messages:
            chat_messages = [{"role": "user", "content": "Hello"}]

        client = _anthropic.Anthropic(api_key=self.api_key)
        anthropic_model = model if model.startswith("claude") else "claude-sonnet-4-6"
        max_tokens = int(kwargs.get("num_predict", self._gen_params["num_predict"]))

        try:
            with client.messages.stream(
                model=anthropic_model,
                max_tokens=max_tokens,
                system=system_prompt,
                messages=chat_messages,
            ) as stream:
                for text in stream.text_stream:
                    yield text
        except Exception as exc:
            raise LLMResponseError(f"Anthropic API error: {exc}") from exc

    def is_anthropic_available(self) -> bool:
        """Return True if the Anthropic API key is set and the package is installed."""
        if self.provider != "anthropic":
            return False
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False
        return bool(self.api_key)

    # ── Helpers ───────────────────────────────────────────────

    def _auth_headers(self) -> dict:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def build_messages(
        self,
        system_prompt: str,
        history: list[dict],
        user_message: str,
        context_docs: str = "",
    ) -> list[dict]:
        """
        Assemble the messages array for a chat completion.
        Injects RAG context into the system prompt if provided.
        """
        sys_content = system_prompt
        if context_docs:
            sys_content += (
                "\n\n─── Relevant Knowledge Base Excerpts ───\n"
                + context_docs
                + "\n──────────────────────────────────────────"
            )

        messages = [{"role": "system", "content": sys_content}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_message})
        return messages
