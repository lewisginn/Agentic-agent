"""
prepare_dataset.py
──────────────────
Dataset preparation utilities for fine-tuning.

Sources this script can pull from:
  1. Your own conversations / notes (manual JSONL files)
  2. Hugging Face datasets (Alpaca, OpenOrca, WizardLM-Evol, etc.)
  3. Synthetic generation using your already-running local LLM
  4. Scraped local documents (your RAG knowledge base)

Run examples:
  python training/prepare_dataset.py --source alpaca --output ./training/data/train.jsonl
  python training/prepare_dataset.py --source openorca --samples 5000 --output ./training/data/train.jsonl
  python training/prepare_dataset.py --source local_rag --rag_db ./data/chroma_db --output ./training/data/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ── Dataset sources ───────────────────────────────────────────

# High-quality public instruction datasets available on Hugging Face
RECOMMENDED_DATASETS = {
    "alpaca": {
        "hf_name":   "tatsu-lab/alpaca",
        "split":     "train",
        "map_fn":    lambda x: {"instruction": x["instruction"],
                                "input":       x["input"],
                                "output":      x["output"]},
        "description": "52K general instruction-following samples (Stanford)",
    },
    "openorca": {
        "hf_name":   "Open-Orca/OpenOrca",
        "split":     "train",
        "map_fn":    lambda x: {"instruction": x.get("system_prompt", "") + "\n" + x["question"],
                                "input":       "",
                                "output":      x["response"]},
        "description": "1M+ GPT-4/3.5 instruction traces — great for reasoning",
    },
    "dolly": {
        "hf_name":   "databricks/databricks-dolly-15k",
        "split":     "train",
        "map_fn":    lambda x: {"instruction": x["instruction"],
                                "input":       x.get("context", ""),
                                "output":      x["response"]},
        "description": "15K diverse human-generated instructions (Databricks)",
    },
    "wizard_evol": {
        "hf_name":   "WizardLM/WizardLM_evol_instruct_V2_196k",
        "split":     "train",
        "map_fn":    lambda x: {"instruction": x["conversations"][0]["value"],
                                "input":       "",
                                "output":      x["conversations"][1]["value"]},
        "description": "196K evolved instructions — strong for coding & reasoning",
    },
    "code_alpaca": {
        "hf_name":   "sahil2801/CodeAlpaca-20k",
        "split":     "train",
        "map_fn":    lambda x: {"instruction": x["instruction"],
                                "input":       x.get("input", ""),
                                "output":      x["output"]},
        "description": "20K code-focused instruction samples",
    },
}


def download_hf_dataset(
    source_name: str,
    max_samples: int | None = None,
) -> list[dict]:
    """Download and normalize a Hugging Face dataset."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Run: pip install datasets")

    if source_name not in RECOMMENDED_DATASETS:
        raise ValueError(f"Unknown source: {source_name}. Choose from: {list(RECOMMENDED_DATASETS)}")

    info = RECOMMENDED_DATASETS[source_name]
    logger.info("Downloading %s: %s", source_name, info["description"])

    dataset = load_dataset(info["hf_name"], split=info["split"])

    if max_samples and len(dataset) > max_samples:
        dataset = dataset.shuffle(seed=42).select(range(max_samples))

    samples = []
    for item in dataset:
        try:
            mapped = info["map_fn"](item)
            if mapped.get("output"):
                samples.append(mapped)
        except Exception:
            continue

    logger.info("Loaded %d samples from %s", len(samples), source_name)
    return samples


def generate_synthetic_samples(
    topics: list[str],
    llm_base_url: str = "http://localhost:11434",
    model: str = "llama3:8b",
    samples_per_topic: int = 20,
) -> list[dict]:
    """
    Use your local LLM to generate synthetic training data.
    Great for making the model better at YOUR specific domain.
    """
    import requests

    samples = []
    prompt_template = """
Generate {n} diverse instruction-response pairs about the topic: "{topic}"

Return ONLY a JSON array with this structure:
[
  {{"instruction": "...", "input": "", "output": "..."}},
  ...
]

Rules:
- Instructions should be varied (how-to, explain, compare, write, etc.)
- Outputs must be detailed, accurate, and helpful
- No meta-commentary — just the JSON array
"""

    for topic in topics:
        prompt = prompt_template.format(n=samples_per_topic, topic=topic)
        logger.info("Generating samples for topic: %s", topic)
        try:
            resp = requests.post(
                f"{llm_base_url}/api/generate",
                json={"model": model, "prompt": prompt, "stream": False},
                timeout=120,
            )
            resp.raise_for_status()
            text = resp.json().get("response", "")

            # Extract JSON array from response
            import re
            match = re.search(r"\[.*\]", text, re.DOTALL)
            if match:
                raw = json.loads(match.group())
                for item in raw:
                    if "instruction" in item and "output" in item:
                        samples.append({
                            "instruction": item["instruction"],
                            "input":       item.get("input", ""),
                            "output":      item["output"],
                        })
        except Exception as exc:
            logger.warning("Failed to generate samples for '%s': %s", topic, exc)

    logger.info("Generated %d synthetic samples.", len(samples))
    return samples


def samples_from_rag_db(db_path: str, max_pairs: int = 1000) -> list[dict]:
    """
    Generate instruction-response pairs from your local knowledge base.
    Turns each RAG chunk into a Q&A pair using the chunk content as ground truth.
    """
    try:
        import chromadb
    except ImportError:
        raise ImportError("chromadb not installed.")

    client     = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection("local_knowledge")
    all_docs   = collection.get(include=["documents", "metadatas"])

    documents = all_docs.get("documents", [])
    random.shuffle(documents)
    documents = documents[:max_pairs]

    samples = []
    for doc in documents:
        if len(doc.strip()) < 50:
            continue
        # Turn each chunk into a "summarize / explain" instruction
        first_sentence = doc.split(".")[0][:100]
        samples.append({
            "instruction": f"Explain the following: {first_sentence}",
            "input":       doc,
            "output":      f"Based on the provided content: {doc[:500]}",
        })

    logger.info("Created %d pairs from RAG database.", len(samples))
    return samples


def save_jsonl(samples: list[dict], output_path: str, val_split: float = 0.1) -> None:
    """Save samples to JSONL, optionally creating a validation split."""
    random.shuffle(samples)
    output  = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    if val_split > 0:
        split_idx = int(len(samples) * (1 - val_split))
        train_data = samples[:split_idx]
        val_data   = samples[split_idx:]

        with open(output, "w", encoding="utf-8") as f:
            for s in train_data:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

        val_path = output.parent / ("val_" + output.name)
        with open(val_path, "w", encoding="utf-8") as f:
            for s in val_data:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

        logger.info(
            "Saved %d train samples → %s\nSaved %d val samples → %s",
            len(train_data), output, len(val_data), val_path,
        )
    else:
        with open(output, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        logger.info("Saved %d samples → %s", len(samples), output)


# ── CLI ───────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare fine-tuning datasets")
    parser.add_argument("--source",  type=str, default="alpaca",
                        choices=list(RECOMMENDED_DATASETS) + ["synthetic", "local_rag"],
                        help="Data source to use")
    parser.add_argument("--output",  type=str, default="./training/data/train.jsonl")
    parser.add_argument("--samples", type=int, default=10000,
                        help="Max samples to download")
    parser.add_argument("--rag_db",  type=str, default="./data/chroma_db",
                        help="ChromaDB path (for local_rag source)")
    parser.add_argument("--llm_url", type=str, default="http://localhost:11434",
                        help="Ollama URL (for synthetic source)")
    parser.add_argument("--model",   type=str, default="llama3:8b",
                        help="Model for synthetic generation")
    parser.add_argument("--topics",  type=str, nargs="+",
                        default=["Python programming", "AI agents", "Windows automation",
                                 "File management", "Data analysis"],
                        help="Topics for synthetic generation")
    args = parser.parse_args()

    if args.source == "synthetic":
        data = generate_synthetic_samples(
            args.topics, args.llm_url, args.model, samples_per_topic=20
        )
    elif args.source == "local_rag":
        data = samples_from_rag_db(args.rag_db, max_pairs=args.samples)
    else:
        data = download_hf_dataset(args.source, max_samples=args.samples)

    if not data:
        logger.error("No samples generated. Check your source and try again.")
    else:
        save_jsonl(data, args.output)
        logger.info(
            "\n✅ Dataset ready.\n"
            "Next step: python training/finetune.py --data %s",
            args.output,
        )
