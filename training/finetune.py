"""
finetune.py
───────────
LoRA / QLoRA fine-tuning script using Unsloth + Hugging Face TRL.

What this does:
  1. Loads a base model (Llama-3, Mistral, etc.) in 4-bit quantized form
  2. Attaches LoRA adapters to reduce VRAM footprint
  3. Fine-tunes on your custom JSONL dataset
  4. Saves the LoRA weights to ./output/lora_adapter/
  5. Optionally merges LoRA weights into the full model for Ollama export

──────────────────────────────────────────────────────────────────────
REQUIREMENTS (install in a separate training venv):
  pip install -r requirements_training.txt

HARDWARE:
  • Minimum: 8 GB VRAM (use 4-bit QLoRA with a 7B model)
  • Recommended: 16 GB+ VRAM for 8B / 13B models

DATASET FORMAT (./training/data/train.jsonl):
  One JSON object per line:
    {"instruction": "...", "input": "...", "output": "..."}
  OR the Alpaca format (see prepare_dataset.py for conversion helpers).

USAGE:
  cd LocalAgent
  python training/finetune.py --config training/train_config.yaml

──────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ── Default Training Config ───────────────────────────────────

DEFAULT_CONFIG = {
    # Base model to fine-tune (HuggingFace hub ID or local path)
    "base_model": "unsloth/Meta-Llama-3-8B-Instruct",

    # LoRA hyperparameters
    "lora_r":         16,       # Rank — higher = more capacity, more VRAM
    "lora_alpha":     32,       # Scaling factor (typically 2x rank)
    "lora_dropout":   0.05,
    "lora_target_modules": [    # Which projection layers to adapt
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],

    # Quantization
    "load_in_4bit":       True,   # QLoRA — drastically reduces VRAM
    "bnb_4bit_compute_dtype": "float16",

    # Dataset
    "train_data":     "./training/data/train.jsonl",
    "val_data":       "./training/data/val.jsonl",   # optional
    "max_seq_length": 2048,

    # Training
    "output_dir":         "./training/output/lora_adapter",
    "num_epochs":         3,
    "per_device_batch":   2,
    "gradient_accumulation": 4,
    "learning_rate":      2e-4,
    "weight_decay":       0.01,
    "warmup_steps":       10,
    "lr_scheduler":       "cosine",
    "optimizer":          "adamw_8bit",   # memory-efficient optimizer
    "fp16":               True,
    "logging_steps":      10,
    "save_steps":         100,
    "eval_steps":         100,

    # Merge LoRA into base after training (needed for Ollama GGUF export)
    "merge_and_save":     False,
    "merged_output_dir":  "./training/output/merged_model",
}


# ── Prompt Templates ──────────────────────────────────────────

ALPACA_TEMPLATE = """\
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""


CHATML_TEMPLATE = """\
<|im_start|>system
You are a helpful AI assistant.
<|im_end|>
<|im_start|>user
{instruction}

{input}<|im_end|>
<|im_start|>assistant
{output}<|im_end|>"""


def format_sample(sample: dict, template: str = "alpaca") -> str:
    """Format a dataset sample into a training string."""
    instruction = sample.get("instruction", "")
    inp         = sample.get("input", "")
    output      = sample.get("output", "")

    if template == "chatml":
        return CHATML_TEMPLATE.format(instruction=instruction, input=inp, output=output)
    return ALPACA_TEMPLATE.format(instruction=instruction, input=inp, output=output)


# ── Main Training Function ────────────────────────────────────

def train(config: dict) -> None:
    logger.info("Starting LoRA fine-tuning with Unsloth…")

    # ── 1. Check GPU ─────────────────────────────────────────
    import torch
    if not torch.cuda.is_available():
        logger.warning(
            "No CUDA GPU detected! Training on CPU will be extremely slow. "
            "Consider using Google Colab or a cloud GPU instance."
        )

    # ── 2. Load model with Unsloth ────────────────────────────
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        logger.error("Unsloth not installed. Run: pip install unsloth[colab-new]")
        sys.exit(1)

    logger.info("Loading base model: %s", config["base_model"])
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name     = config["base_model"],
        max_seq_length = config["max_seq_length"],
        dtype          = None,   # Auto-detect
        load_in_4bit   = config["load_in_4bit"],
    )

    # ── 3. Attach LoRA adapters ───────────────────────────────
    logger.info(
        "Attaching LoRA adapters (r=%d, alpha=%d)…",
        config["lora_r"], config["lora_alpha"]
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r                  = config["lora_r"],
        target_modules     = config["lora_target_modules"],
        lora_alpha         = config["lora_alpha"],
        lora_dropout       = config["lora_dropout"],
        bias               = "none",
        use_gradient_checkpointing = "unsloth",
        random_state       = 42,
        use_rslora         = False,
        loftq_config       = None,
    )

    # ── 4. Load dataset ───────────────────────────────────────
    from datasets import load_dataset

    train_path = Path(config["train_data"])
    if not train_path.exists():
        logger.error("Training data not found: %s", train_path)
        logger.info(
            "Create it with prepare_dataset.py or add samples manually.\n"
            'Format: {"instruction": "...", "input": "...", "output": "..."}'
        )
        sys.exit(1)

    logger.info("Loading dataset from %s", train_path)
    dataset = load_dataset("json", data_files={"train": str(train_path)}, split="train")

    # Format samples into training strings
    def preprocess(examples):
        texts = [
            format_sample(
                {"instruction": i, "input": inp, "output": o},
                template="alpaca",
            ) + tokenizer.eos_token
            for i, inp, o in zip(
                examples.get("instruction", [""]*len(examples["output"])),
                examples.get("input",       [""]*len(examples["output"])),
                examples["output"],
            )
        ]
        return {"text": texts}

    dataset = dataset.map(preprocess, batched=True, remove_columns=dataset.column_names)
    logger.info("Dataset size: %d samples", len(dataset))

    # ── 5. Configure SFTTrainer ───────────────────────────────
    from trl import SFTTrainer
    from transformers import TrainingArguments

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir             = str(output_dir),
        num_train_epochs       = config["num_epochs"],
        per_device_train_batch_size = config["per_device_batch"],
        gradient_accumulation_steps = config["gradient_accumulation"],
        learning_rate          = config["learning_rate"],
        weight_decay           = config["weight_decay"],
        warmup_steps           = config["warmup_steps"],
        lr_scheduler_type      = config["lr_scheduler"],
        optim                  = config["optimizer"],
        fp16                   = config.get("fp16", True) and torch.cuda.is_available(),
        logging_steps          = config["logging_steps"],
        save_strategy          = "steps",
        save_steps             = config["save_steps"],
        report_to              = "none",   # Set to "wandb" to enable tracking
        seed                   = 42,
    )

    trainer = SFTTrainer(
        model           = model,
        tokenizer       = tokenizer,
        train_dataset   = dataset,
        dataset_text_field = "text",
        max_seq_length  = config["max_seq_length"],
        args            = training_args,
    )

    # ── 6. Train ──────────────────────────────────────────────
    logger.info("Starting training…")
    trainer_stats = trainer.train()
    logger.info("Training complete. Stats: %s", trainer_stats)

    # ── 7. Save LoRA adapter ──────────────────────────────────
    logger.info("Saving LoRA adapter to %s", output_dir)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # ── 8. Optional: Merge + save full model ──────────────────
    if config.get("merge_and_save"):
        merged_dir = Path(config["merged_output_dir"])
        merged_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Merging LoRA weights into base model → %s", merged_dir)
        model.save_pretrained_merged(
            str(merged_dir),
            tokenizer,
            save_method="merged_16bit",   # or "merged_4bit_forced" / "lora"
        )
        logger.info("Merged model saved.")
        logger.info(
            "\nTo convert to GGUF for Ollama:\n"
            "  python -m llama_cpp.convert --outfile ./output/model.gguf "
            "--outtype q4_k_m %s",
            merged_dir,
        )

    logger.info("Fine-tuning pipeline complete.")


# ── CLI ───────────────────────────────────────────────────────

def load_yaml_config(path: str) -> dict:
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoRA Fine-Tune a local LLM")
    parser.add_argument("--config", type=str, help="Path to YAML training config file.")
    parser.add_argument("--model",  type=str, help="Override base model.")
    parser.add_argument("--data",   type=str, help="Override training data path.")
    parser.add_argument("--epochs", type=int, help="Override number of epochs.")
    parser.add_argument("--merge",  action="store_true", help="Merge LoRA after training.")
    args = parser.parse_args()

    config = DEFAULT_CONFIG.copy()

    if args.config and Path(args.config).exists():
        file_config = load_yaml_config(args.config)
        config.update(file_config)

    # CLI overrides
    if args.model:  config["base_model"] = args.model
    if args.data:   config["train_data"] = args.data
    if args.epochs: config["num_epochs"] = args.epochs
    if args.merge:  config["merge_and_save"] = True

    train(config)
