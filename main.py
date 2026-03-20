"""
main.py
───────
LocalAgent — entry point.

Usage:
  python main.py
  python main.py --headless "What files are on my Desktop?"
  python main.py --install-deps
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# ── Add project root to path ──────────────────────────────────
ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))

# ── Logging setup ─────────────────────────────────────────────
from config import get_config

_cfg = get_config()
_log_level = getattr(logging, _cfg.get("logging.level", "INFO").upper(), logging.INFO)
log_dir    = Path(_cfg.get("logging.log_path", "./data/logs/agent.log")).parent
log_dir.mkdir(parents=True, exist_ok=True)

handlers = [logging.StreamHandler(sys.stdout)]
if _cfg.get("logging.log_to_file", True):
    from logging.handlers import RotatingFileHandler
    handlers.append(
        RotatingFileHandler(
            _cfg.get("logging.log_path", "./data/logs/agent.log"),
            maxBytes=_cfg.get("logging.max_file_size_mb", 10) * 1024 * 1024,
            backupCount=_cfg.get("logging.backup_count", 3),
            encoding="utf-8",
        )
    )

logging.basicConfig(
    level=_log_level,
    format="%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
    handlers=handlers,
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("chromadb").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


# ── Headless / CLI mode ───────────────────────────────────────

def run_headless(prompt: str) -> None:
    """Run a single agent turn without the GUI, printing to stdout."""
    from core.llm_client import LLMClient
    from core.memory import ConversationMemory
    from core.tools.file_tools import register_file_tools
    from core.tools.terminal_tools import register_terminal_tools
    from core.tools.web_tools import register_web_tools
    from core.tools.self_modify_tools import register_self_modify_tools
    from core.tools.tool_registry import ToolRegistry
    from core.agent_loop import AgentLoop
    from rag.retriever import RAGRetriever
    from rag.vector_store import VectorStore

    tools  = ToolRegistry()
    register_file_tools(tools)
    register_terminal_tools(tools)
    register_web_tools(tools)
    register_self_modify_tools(tools)

    llm    = LLMClient()
    memory = ConversationMemory()

    try:
        vs  = VectorStore()
        rag = RAGRetriever(vs)
    except Exception:
        rag = None

    agent = AgentLoop(tools, llm, memory, rag)
    print(f"\nUser: {prompt}\n")
    print("Agent: ", end="", flush=True)

    for event in agent.run(prompt):
        if event["type"] == "token":
            print(event["data"], end="", flush=True)
        elif event["type"] == "status":
            pass
        elif event["type"] == "error":
            print(f"\n[Error] {event['data']}")

    print("\n")


# ── Dependency install helper ─────────────────────────────────

def install_deps() -> None:
    import subprocess
    req_file = ROOT / "requirements.txt"
    print(f"Installing dependencies from {req_file}…")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(req_file)],
        check=True,
    )
    print("\n✅ Done. Run `python main.py` to launch LocalAgent.")


# ── Launch GUI ────────────────────────────────────────────────

def launch_gui() -> None:
    # Try TkinterDnD2 for drag-and-drop support
    try:
        from tkinterdnd2 import TkinterDnD
        import customtkinter as ctk

        class DndCTk(TkinterDnD.Tk):
            """CTk root with drag-and-drop support via TkinterDnD2."""
            pass

        # Monkey-patch CTk to use TkinterDnD root
        # For simplicity, we fall back to normal CTk if this fails
        raise NotImplementedError  # Use simpler approach below
    except Exception:
        pass

    # Standard launch
    try:
        from gui.main_window import MainWindow
        logger.info("Launching LocalAgent GUI…")
        app = MainWindow()
        app.run()
    except Exception as exc:
        logger.critical(
            "GUI crashed during startup: %s", exc, exc_info=True
        )
        # Also print to stderr so the launcher can surface it
        import traceback
        traceback.print_exc()
        sys.exit(1)


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LocalAgent — 100% local AI agent with native GUI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                          Launch the GUI
  python main.py --headless "List my Desktop files"
  python main.py --install-deps           Install Python dependencies
  python main.py --prepare-data alpaca    Download Alpaca fine-tuning dataset
        """,
    )
    parser.add_argument(
        "--headless",
        type=str,
        metavar="PROMPT",
        help="Run a single agent query without the GUI",
    )
    parser.add_argument(
        "--install-deps",
        action="store_true",
        help="Install Python dependencies from requirements.txt",
    )
    parser.add_argument(
        "--prepare-data",
        type=str,
        metavar="SOURCE",
        help="Download fine-tuning dataset (e.g. alpaca, openorca, dolly)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"LocalAgent {_cfg.get('app.version', '1.0.0')}",
    )
    args = parser.parse_args()

    if args.install_deps:
        install_deps()

    elif args.headless:
        run_headless(args.headless)

    elif args.prepare_data:
        from training.prepare_dataset import download_hf_dataset, save_jsonl
        data = download_hf_dataset(args.prepare_data, max_samples=10000)
        save_jsonl(data, "./training/data/train.jsonl")

    else:
        launch_gui()
