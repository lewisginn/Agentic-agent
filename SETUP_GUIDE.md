# LocalAgent — Complete Setup Guide

> 100% local, offline-capable AI agent with a native Windows GUI.

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.10 – 3.12 | [python.org](https://python.org) — check "Add to PATH" |
| Ollama | Latest | [ollama.ai](https://ollama.ai) |
| CUDA GPU | Optional | Required for fast inference & fine-tuning |

---

## Getting Started — One Double-Click

**Double-click `launch.pyw`.**  That's it.

The launcher is a single graphical window with three tabs that replaces all
the old `.bat` files:

| Tab | What it does |
|---|---|
| **Launch** | Checks Python, venv, Ollama, and your model — then launches the agent |
| **Setup** | Installs everything: creates `.venv`, runs `pip install`, pulls your chosen Ollama model |
| **Training** | Sets up `.venv_train`, installs PyTorch + Unsloth, downloads a starter dataset |

**First run** (no `.venv` yet): the launcher opens on the **Setup** tab automatically.
Pick a model from the dropdown and click **Start Setup** — it handles the rest with a live log.

**Every run after that**: opens on the **Launch** tab, runs checks, and the green **Launch →** button appears when everything is ready.

> **No terminal ever required.** On the very first double-click, if `customtkinter` isn't installed yet, a small plain window will install it automatically and relaunch. All subsequent setup happens inside the graphical launcher.

---

## Step 4 — Build Your Knowledge Base (RAG)

Drag-and-drop any of these into the chat window:
- PDF documents
- Word documents (.docx)
- Python / JS / Markdown files
- CSV files
- Plain text files

Or click **📎** → browse files → they'll be chunked, embedded, and stored locally.

Your indexed documents survive app restarts (stored in `./data/chroma_db/`).

---

## Step 5 — Fine-Tune (Optional — GPU Required)

### 5a. Set up the training environment

```powershell
# Create a SEPARATE venv for training (avoids GPU dependency conflicts)
python -m venv .venv_train
.venv_train\Scripts\activate

# Install training dependencies
pip install -r requirements_training.txt
```

### 5b. Download a training dataset

```powershell
# Option A: Download the Alpaca dataset (52K general instructions)
python training/prepare_dataset.py --source alpaca --output training/data/train.jsonl

# Option B: Download OpenOrca (1M+ GPT-4 traces — best for reasoning)
python training/prepare_dataset.py --source openorca --samples 10000 --output training/data/train.jsonl

# Option C: Generate synthetic data from YOUR local LLM (fully offline!)
python training/prepare_dataset.py --source synthetic \
  --topics "Python coding" "Windows automation" "File management" \
  --output training/data/train.jsonl

# Option D: Generate Q&A pairs from your RAG knowledge base
python training/prepare_dataset.py --source local_rag \
  --rag_db ./data/chroma_db \
  --output training/data/train.jsonl
```

### 5c. Run the fine-tuning

```powershell
# Start training (uses QLoRA — minimises VRAM)
python training/finetune.py \
  --model "unsloth/Meta-Llama-3-8B-Instruct" \
  --data training/data/train.jsonl \
  --epochs 3

# The LoRA adapter is saved to ./output/lora_adapter/
```

### 5d. Export to Ollama (GGUF format)

```powershell
# Merge LoRA into the full model
python training/finetune.py --merge

# Convert to GGUF (required for Ollama)
pip install llama-cpp-python
python -m llama_cpp.convert \
  --outfile ./output/model.gguf \
  --outtype q4_k_m \
  ./output/merged_model

# Create an Ollama Modelfile
cat > ./output/Modelfile << 'EOF'
FROM ./model.gguf
PARAMETER temperature 0.7
SYSTEM "You are Aria, a highly capable AI assistant."
EOF

# Register with Ollama
ollama create my-aria -f ./output/Modelfile

# Update config.yaml to use your new model
# llm.model: "my-aria"
```

---

## Recommended Public Training Datasets

| Dataset | Size | Best For |
|---|---|---|
| `tatsu-lab/alpaca` | 52K | General instruction following |
| `Open-Orca/OpenOrca` | 1M+ | Reasoning, complex tasks |
| `databricks/databricks-dolly-15k` | 15K | Diverse human-generated |
| `WizardLM/WizardLM_evol_instruct_V2_196k` | 196K | Coding & reasoning |
| `sahil2801/CodeAlpaca-20k` | 20K | Code-focused tasks |

All are freely available on Hugging Face.

---

## Configuration

Edit `config/config.yaml` to change:
- LLM provider, model, API port
- Agent persona and tool permissions
- RAG chunk size and embedding model
- Theme (dark/light) and window size

Or use **⚙ Settings** inside the app.

---

## Architecture Overview

```
LocalAgent/
├── launch.pyw                 ← START HERE — unified launcher (Setup / Launch / Training)
├── main.py                    ← Main app entry point (called by launcher)
├── config/                    ← YAML config + manager
├── core/
│   ├── llm_client.py          ← Ollama / LM Studio API
│   ├── agent_loop.py          ← ReAct reasoning loop
│   ├── memory.py              ← Conversation + session history
│   └── tools/                 ← Tool registry + implementations
│       ├── file_tools.py      ← Read / write / search files
│       ├── terminal_tools.py  ← Safe PowerShell execution
│       └── web_tools.py       ← DuckDuckGo search
├── rag/
│   ├── embeddings.py          ← sentence-transformers (local)
│   ├── vector_store.py        ← ChromaDB
│   ├── ingestion.py           ← PDF / DOCX / code ingestion
│   └── retriever.py           ← Semantic search interface
├── training/
│   ├── finetune.py            ← Unsloth / PEFT LoRA training
│   └── prepare_dataset.py     ← Dataset download + generation
├── gui/
│   ├── main_window.py         ← Root CTk window
│   ├── components/
│   │   ├── chat_view.py       ← Message bubbles + streaming
│   │   ├── sidebar.py         ← Sessions + knowledge base
│   │   ├── settings_panel.py  ← Settings modal
│   │   ├── status_bar.py      ← Agent state indicator
│   │   ├── training_panel.py  ← Fine-tuning control panel
│   │   └── diagnostics_panel.py ← Environment health + agent loop override
│   └── assets/styles.py       ← Dark / light theme constants
└── data/
    ├── chroma_db/             ← Persistent vector store
    ├── sessions/              ← Chat history JSON files
    └── logs/                  ← Application logs
```
