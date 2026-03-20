"""
collect_conversations.py
────────────────────────
Reads all saved conversation sessions from data/sessions/*.json and
appends NEW examples to training/data/collected.jsonl.

Key design:
  • Growing dataset — never deletes old examples so the model sees
    everything cumulatively on each training run.
  • Deduplication — uses a SHA-256 hash to skip already-collected exchanges.
  • Alpaca format  — {"instruction": "<user>", "output": "<assistant>"}
  • Quality filter — skips very short exchanges unlikely to be useful.

Usage:
  python training/collect_conversations.py [--sessions-dir PATH] [--output PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent

# ── Defaults ──────────────────────────────────────────────────
DEFAULT_SESSIONS  = ROOT / "data" / "sessions"
DEFAULT_OUTPUT    = ROOT / "training" / "data" / "collected.jsonl"
DEFAULT_HASHES    = ROOT / "training" / "data" / ".collected_hashes"

# ── Quality thresholds ────────────────────────────────────────
MIN_INSTRUCTION_LEN = 10    # Skip single-word queries
MIN_OUTPUT_LEN      = 30    # Skip one-liner responses


def _hash_pair(instruction: str, output: str) -> str:
    h = hashlib.sha256(f"{instruction}\x00{output}".encode()).hexdigest()
    return h[:16]   # 16 hex chars is plenty for dedup


def _load_hashes(hashes_path: Path) -> set[str]:
    if not hashes_path.exists():
        return set()
    return set(hashes_path.read_text(encoding="utf-8").splitlines())


def _save_hashes(hashes: set[str], hashes_path: Path) -> None:
    hashes_path.parent.mkdir(parents=True, exist_ok=True)
    hashes_path.write_text("\n".join(sorted(hashes)), encoding="utf-8")


def collect(
    sessions_dir: Path = DEFAULT_SESSIONS,
    output_path: Path  = DEFAULT_OUTPUT,
    hashes_path: Path  = DEFAULT_HASHES,
    system_prefix: str = "",    # Optional system context injected into instruction
) -> int:
    """
    Collect new training examples from session files.
    Returns the number of NEW examples added.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hashes_path.parent.mkdir(parents=True, exist_ok=True)

    known_hashes = _load_hashes(hashes_path)
    session_files = sorted(sessions_dir.glob("*.json"))

    if not session_files:
        logger.info("No session files found in %s", sessions_dir)
        return 0

    new_examples: list[dict] = []
    new_hashes:   list[str]  = []

    for sess_file in session_files:
        try:
            data = json.loads(sess_file.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Skipping %s: %s", sess_file.name, exc)
            continue

        # Session format: {"messages": [{"role":"user","content":"..."}, ...]}
        messages = data.get("messages", [])
        if not messages:
            # Try flat list format
            messages = data if isinstance(data, list) else []

        # Walk pairs: user → assistant
        i = 0
        while i < len(messages) - 1:
            msg_a = messages[i]
            msg_b = messages[i + 1]

            if msg_a.get("role") == "user" and msg_b.get("role") == "assistant":
                instruction = msg_a.get("content", "").strip()
                output      = msg_b.get("content", "").strip()

                # Quality filter
                if (len(instruction) < MIN_INSTRUCTION_LEN or
                        len(output) < MIN_OUTPUT_LEN):
                    i += 2
                    continue

                # Deduplication
                h = _hash_pair(instruction, output)
                if h in known_hashes:
                    i += 2
                    continue

                example = {
                    "instruction": instruction,
                    "input":       "",       # Alpaca format: blank when no extra context
                    "output":      output,
                }
                if system_prefix:
                    example["system"] = system_prefix

                new_examples.append(example)
                new_hashes.append(h)
                known_hashes.add(h)
                i += 2
            else:
                i += 1

    if not new_examples:
        logger.info("No new examples found (%d session files checked).",
                    len(session_files))
        return 0

    # Append to growing dataset
    with open(output_path, "a", encoding="utf-8") as f:
        for ex in new_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # Persist updated hashes
    _save_hashes(known_hashes, hashes_path)

    logger.info(
        "Added %d new training examples → %s  (total: %d)",
        len(new_examples),
        output_path,
        sum(1 for _ in open(output_path, encoding="utf-8")),
    )
    return len(new_examples)


def report(output_path: Path = DEFAULT_OUTPUT) -> dict:
    """Return stats about the current collected dataset."""
    if not output_path.exists():
        return {"total": 0, "file": str(output_path), "size_mb": 0.0}
    lines = output_path.read_text(encoding="utf-8").splitlines()
    size  = output_path.stat().st_size / (1024 * 1024)
    return {
        "total":    len(lines),
        "file":     str(output_path),
        "size_mb":  round(size, 2),
    }


# ── CLI ───────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="Collect conversation sessions into a training dataset."
    )
    p.add_argument("--sessions-dir", default=str(DEFAULT_SESSIONS),
                   help="Directory containing session JSON files.")
    p.add_argument("--output",       default=str(DEFAULT_OUTPUT),
                   help="Output JSONL path.")
    p.add_argument("--hashes",       default=str(DEFAULT_HASHES),
                   help="Deduplication hashes file.")
    p.add_argument("--report",       action="store_true",
                   help="Print dataset stats and exit.")
    args = p.parse_args()

    if args.report:
        stats = report(Path(args.output))
        print(json.dumps(stats, indent=2))
        return

    n = collect(
        sessions_dir=Path(args.sessions_dir),
        output_path=Path(args.output),
        hashes_path=Path(args.hashes),
    )
    sys.exit(0 if n >= 0 else 1)


if __name__ == "__main__":
    main()
