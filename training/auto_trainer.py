"""
auto_trainer.py
───────────────
Fully automated self-improvement training pipeline.

Pipeline:
  1. Collect new conversations  (collect_conversations.py)
  2. Check dataset has enough new examples to justify retraining
  3. Fine-tune on the FULL growing dataset  (finetune.py)
     → Uses the previous adapter as starting point if available
       so capabilities are CUMULATIVE, never reset.
  4. Export the trained adapter to Ollama
  5. Optionally hot-swap the running agent to the new model
  6. Write a training report → data/logs/training_YYYYMMDD.json

Designed to be called by the nightly scheduled task, but can also
be run manually:
  python training/auto_trainer.py [--dry-run] [--force]

Flags:
  --dry-run   Collect data and report, but do not train.
  --force     Train even if fewer than MIN_NEW_EXAMPLES were collected.
  --min N     Override the minimum new examples threshold (default: 5).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

ROOT              = Path(__file__).parent.parent
TRAINING_DIR      = ROOT / "training"
COLLECTED_JSONL   = TRAINING_DIR / "data" / "collected.jsonl"
OUTPUT_DIR        = TRAINING_DIR / "output"
LOG_DIR           = ROOT / "data" / "logs"
CONFIG_YAML       = ROOT / "config" / "config.yaml"

VENV_TRAIN_PY_WIN = ROOT / ".venv_train" / "Scripts" / "python.exe"
VENV_TRAIN_PY_NIX = ROOT / ".venv_train" / "bin" / "python3"

MIN_NEW_EXAMPLES  = 5       # Don't retrain unless at least this many new examples


def _venv_python() -> Path:
    if os.name == "nt" and VENV_TRAIN_PY_WIN.exists():
        return VENV_TRAIN_PY_WIN
    if VENV_TRAIN_PY_NIX.exists():
        return VENV_TRAIN_PY_NIX
    return Path(sys.executable)


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)


def _find_best_adapter() -> Path | None:
    """Return the most recently modified adapter directory, if any."""
    if not OUTPUT_DIR.exists():
        return None
    adapters = [
        d for d in OUTPUT_DIR.iterdir()
        if d.is_dir() and (d / "adapter_config.json").exists()
    ]
    if not adapters:
        return None
    return max(adapters, key=lambda d: d.stat().st_mtime)


def _update_config_model(model_name: str) -> bool:
    """Update config.yaml to use a new model."""
    try:
        import re
        if not CONFIG_YAML.exists():
            return False
        content = CONFIG_YAML.read_text(encoding="utf-8")
        new_content = re.sub(
            r'(^\s*model:\s*")[^"]*(")',
            rf'\g<1>{model_name}\g<2>',
            content, count=1, flags=re.MULTILINE,
        )
        CONFIG_YAML.write_text(new_content, encoding="utf-8")
        logger.info("Config updated: model = %s", model_name)
        return True
    except Exception as exc:
        logger.warning("Could not update config: %s", exc)
        return False


def run_pipeline(
    dry_run: bool = False,
    force:   bool = False,
    min_new: int  = MIN_NEW_EXAMPLES,
) -> dict:
    """
    Run the full self-improvement pipeline.
    Returns a report dict.
    """
    report = {
        "timestamp":     datetime.now().isoformat(),
        "dry_run":       dry_run,
        "new_examples":  0,
        "total_examples":0,
        "training_ran":  False,
        "export_ok":     False,
        "model_name":    None,
        "errors":        [],
    }

    # ── 1. Collect conversations ──────────────────────────────
    logger.info("=== Step 1/4: Collecting conversations ===")
    try:
        from training.collect_conversations import collect, report as ds_report
        new_n = collect()
        report["new_examples"] = new_n
        stats = ds_report()
        report["total_examples"] = stats["total"]
        logger.info("Dataset: %d total examples (%d new)", stats["total"], new_n)
    except Exception as exc:
        msg = f"Collection failed: {exc}"
        logger.error(msg)
        report["errors"].append(msg)
        # Don't abort — we might still have old data to train on

    total = _count_jsonl(COLLECTED_JSONL)
    report["total_examples"] = total

    # ── 2. Check threshold ────────────────────────────────────
    logger.info("=== Step 2/4: Threshold check ===")
    if not force and report["new_examples"] < min_new:
        logger.info(
            "Only %d new examples (threshold: %d). Skipping training. "
            "Use --force to override.",
            report["new_examples"], min_new,
        )
        if not dry_run:
            _write_report(report)
        return report

    if total == 0:
        logger.warning("No training data found. Skipping.")
        _write_report(report)
        return report

    if dry_run:
        logger.info("[DRY RUN] Would train on %d examples. Exiting.", total)
        _write_report(report)
        return report

    # ── 3. Fine-tune ──────────────────────────────────────────
    logger.info("=== Step 3/4: Fine-tuning ===")
    report["training_ran"] = True

    python = _venv_python()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    run_name  = f"auto_{timestamp}"
    out_dir   = OUTPUT_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check for a previous adapter to continue from
    prev_adapter = _find_best_adapter()
    base_arg = []
    if prev_adapter and prev_adapter != out_dir:
        logger.info("Continuing from previous adapter: %s", prev_adapter)
        base_arg = ["--base_model", str(prev_adapter)]

    finetune_cmd = [
        str(python),
        str(TRAINING_DIR / "finetune.py"),
        "--data",        str(COLLECTED_JSONL),
        "--output_dir",  str(out_dir),
        "--run_name",    run_name,
        "--epochs",      "1",          # 1 epoch per nightly run — keeps it fast
        "--merge",                      # Merge weights for Ollama export
        *base_arg,
    ]

    logger.info("Running: %s", " ".join(str(x) for x in finetune_cmd))
    t0 = time.time()

    result = subprocess.run(
        finetune_cmd,
        cwd=str(ROOT),
        capture_output=False,   # Let training output stream to console/logs
        timeout=7200,           # 2-hour hard timeout
    )

    elapsed = time.time() - t0
    logger.info("Training finished in %.1f minutes (rc=%d)",
                elapsed / 60, result.returncode)

    if result.returncode != 0:
        msg = f"Fine-tuning exited with code {result.returncode}"
        report["errors"].append(msg)
        logger.error(msg)
        _write_report(report)
        return report

    # ── 4. Export to Ollama ───────────────────────────────────
    logger.info("=== Step 4/4: Exporting to Ollama ===")

    # Check for GGUF or merged model
    gguf_files = list(out_dir.rglob("*.gguf"))
    merged_dir = out_dir / "merged"

    model_name = f"localagent-{timestamp}"

    try:
        if gguf_files:
            gguf_path = gguf_files[0]
            modelfile_content = (
                f"FROM {gguf_path.as_posix()}\n"
                f"PARAMETER temperature 0.7\n"
                f"PARAMETER top_p 0.9\n"
            )
        elif merged_dir.exists():
            modelfile_content = (
                f"FROM {merged_dir.as_posix()}\n"
                f"PARAMETER temperature 0.7\n"
                f"PARAMETER top_p 0.9\n"
            )
        else:
            logger.warning("No GGUF or merged model found — skipping Ollama export.")
            report["errors"].append("No exported model file found for Ollama import.")
            _write_report(report)
            return report

        modelfile_path = out_dir / "Modelfile"
        modelfile_path.write_text(modelfile_content, encoding="utf-8")

        create_result = subprocess.run(
            ["ollama", "create", model_name, "-f", str(modelfile_path)],
            capture_output=True, text=True, timeout=300, cwd=str(ROOT),
        )

        if create_result.returncode == 0:
            report["export_ok"]  = True
            report["model_name"] = model_name
            logger.info("✅ Model exported to Ollama as: %s", model_name)
            _update_config_model(model_name)
        else:
            msg = f"Ollama export failed: {create_result.stderr[:500]}"
            report["errors"].append(msg)
            logger.warning(msg)

    except Exception as exc:
        msg = f"Export step error: {exc}"
        report["errors"].append(msg)
        logger.error(msg)

    _write_report(report)
    return report


def _write_report(report: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    date_str    = datetime.now().strftime("%Y%m%d")
    report_path = LOG_DIR / f"training_report_{date_str}.json"
    try:
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Report written → %s", report_path)
    except Exception as exc:
        logger.warning("Could not write report: %s", exc)


# ── CLI ───────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="Automated nightly self-improvement training pipeline."
    )
    p.add_argument("--dry-run", action="store_true",
                   help="Collect data only; do not train.")
    p.add_argument("--force",   action="store_true",
                   help="Train even if new examples < threshold.")
    p.add_argument("--min",     type=int, default=MIN_NEW_EXAMPLES,
                   help=f"Min new examples to trigger training (default: {MIN_NEW_EXAMPLES}).")
    args = p.parse_args()

    report = run_pipeline(
        dry_run=args.dry_run,
        force=args.force,
        min_new=args.min,
    )

    if report["errors"]:
        logger.warning("Pipeline completed with %d error(s).", len(report["errors"]))
        sys.exit(1)

    logger.info("Pipeline completed successfully.")
    sys.exit(0)


if __name__ == "__main__":
    main()
