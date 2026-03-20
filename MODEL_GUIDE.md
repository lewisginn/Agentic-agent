# LocalAgent — Model Quick-Reference Guide

All 14 models from `pull_models.bat` are now installed. Here's what each one is best at and how to switch to it.

---

## How to Switch Models

**Option A — In the app:** Click ⚙ Settings → change the **Model** field → Save.

**Option B — Edit config directly:** Open `config/config.yaml` and change:
```yaml
llm:
  model: "MODEL_NAME_HERE"
```
The change takes effect next time you send a message (no restart needed).

---

## Model Directory (All 14 Installed)

### Embedding Models (used by RAG — don't chat with these)

| Model | Size | Use |
|---|---|---|
| `nomic-embed-text` | 274 MB | Fast RAG embeddings — default for Chroma |
| `mxbai-embed-large` | 670 MB | Higher-quality embeddings for better search |

To use `mxbai-embed-large` for RAG, set `rag.embedding_model` in config.yaml.

---

### Small / Fast Models (great for quick tasks, low VRAM)

| Model | Size | Best For |
|---|---|---|
| `llama3.2:3b` | ~2 GB | Quick answers, low-power machines |
| `phi3.5:3.8b` | ~2.2 GB | Surprisingly smart for its size — good coding |

Switch to these if you want **instant** responses and don't need maximum quality.

---

### Mid-Range Workhorses (7–12 B — good all-rounders)

| Model | Size | Best For |
|---|---|---|
| `llama3.1:8b` | ~4.7 GB | **Best general default** — fast + capable |
| `deepseek-r1:8b` | ~4.7 GB | **Best reasoning** at this size — think step by step |
| `gemma2:9b` | ~5.4 GB | Google model — excellent instruction following |
| `mistral-nemo:12b` | ~7.1 GB | Strong coding + multilingual |

---

### 14 B Powerhouses (best quality, fits in 16 GB VRAM)

| Model | Size | Best For |
|---|---|---|
| `qwen2.5:14b` | ~9 GB | **Current default** — great all-rounder, fast |
| `deepseek-r1:14b` | ~9 GB | **Best reasoning** — math, logic, complex analysis |
| `phi4:14b` | ~8.5 GB | **Best science/math** — Microsoft flagship |
| `qwen2.5-coder:14b` | ~8.9 GB | **Best coding** — outperforms GPT-4 on code tasks |

---

### Vision / Multimodal

| Model | Size | Best For |
|---|---|---|
| `llava:13b` | ~8 GB | **Image understanding** — drop an image, ask questions |

> To use LLaVA with images in LocalAgent, drop an image file into the chat (drag-and-drop or 📎).

---

### Large Model (needs RAM offload)

| Model | Size | Best For |
|---|---|---|
| `mixtral:8x7b` | ~26 GB | **Fastest at complex tasks** — MoE architecture, needs ~26 GB total (VRAM + RAM) |

> ⚠ mixtral:8x7b is big. It works via RAM offload on 16 GB VRAM + 32 GB RAM, but will be slower than the 14B models. Use it for tasks where quality matters more than speed.

---

## Recommended Profiles

### Daily driver (speed + quality balance)
```yaml
model: "qwen2.5:14b"
```

### Best for coding
```yaml
model: "qwen2.5-coder:14b"
```

### Best for reasoning / math / analysis
```yaml
model: "deepseek-r1:14b"
```

### Fastest possible responses
```yaml
model: "llama3.1:8b"
```

### Best overall quality (if you have time to wait)
```yaml
model: "mixtral:8x7b"
```

---

## Fine-Tuning Note

The fine-tune pipeline (`_run_finetune.bat`) trains a LoRA adapter on top of a **Hugging Face base model**, not an Ollama model. The default base is `unsloth/Meta-Llama-3-8B-Instruct`. After training, you export to GGUF and load into Ollama as a custom model. See `SETUP_GUIDE.md` → Step 5 for the full export process.

---

## Verify All Models Are Installed

Run in a terminal:
```
ollama list
```
You should see all 14 models listed. If any are missing, re-run `pull_models.bat` — it will skip models that are already present.

---

*Generated 2026-03-07 — LocalAgent project*
