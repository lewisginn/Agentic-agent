# LocalAgent — 24-Hour Diagnostic Report (Evening Run)
**Run date:** 2026-03-07 — ~18:00 EST
**Scheduled task:** `advance-coding-project`

---

## Executive Summary

**Status: All systems green — fine-tuning remains the only open item.**

No new agent sessions since the PM run (05:34 last session). GUI has continued launching cleanly. Training data is healthy at 80,985 total examples across all sources. Still no LoRA adapter — fine-tuning has not been triggered. Previous diagnostics added the Loss Curve / Readiness panel + sidebar button. This run adds a **Conversation Harvest Monitor** panel to give a live view of the data-collection pipeline and surface the exact reason why `collected.jsonl` has only 1 example.

---

## 1. Training & State Audit

### GUI / Agent Runtime — Status: ✅ STABLE

Latest `agent.log` entry: `2026-03-07 06:19 — _build_ui: complete`. No new launches since the PM report. The persistent non-critical warning remains:

> `RAG init failed (non-critical): unable to infer type for attribute "chroma_server_nofile"`

No crashes. The `#000000cc` RGBA bug from yesterday evening was resolved and has not recurred.

### Agent Loop — Status: ✅ WORKING (no new sessions since 05:34)

| Session | Timestamp | Content |
|---|---|---|
| `session_1772853900.json` | 2026-03-06 (pre-PM) | Pre-existing |
| `session_1772854131.json` | 2026-03-06 (pre-PM) | Pre-existing |
| `session_1772854233.json` | 2026-03-06 (pre-PM) | Pre-existing |
| `session_1772878622.json` | 2026-03-07 05:17 | Greeting ✅ |
| `session_1772879538.json` | 2026-03-07 05:34 | `file_write` tool call ✅ |

No new sessions since 05:34. Agent is idle and waiting for interaction.

### Fine-Tuning — Status: ❌ NOT STARTED (unchanged)

| Item | Status |
|---|---|
| `training/output/lora_adapter/` | Does not exist |
| `trainer_state.json` | Does not exist |
| Training checkpoints | None |

`_run_finetune.bat` is present and configured. **Fine-tuning has not been launched.**

### Training Dataset — Status: ✅ HEALTHY

| File | Lines | Notes |
|---|---|---|
| `alpaca.jsonl` | 51,974 | General instruction-following |
| `code_alpaca.jsonl` | 20,016 | Code-focused training |
| `train.jsonl` | 8,994 | Custom/curated data |
| `collected.jsonl` | **1** | Only 1 from 5 sessions (see below) |
| **Total** | **80,985** | ✅ Healthy volume for a LoRA run |

**Why is `collected.jsonl` only 1 example?** The quality filter in `collect_conversations.py` requires: instruction ≥ 10 chars AND output ≥ 30 chars. Most sessions contain greetings or short tool calls that don't clear the output threshold. Only the `session_1772879538.json` `file_write` interaction produced a harvestable pair. This is expected at this stage — every additional real conversation adds more.

---

## 2. Model Interrogation — Feedback Loop

Direct inference to Ollama on `localhost:11434` is unreachable from the Linux diagnostic VM. Indirect evidence from session logs confirms `qwen2.5:14b` responding correctly (tool calls executing, file writes completing).

**Bottleneck classification (unchanged):**

| Category | Status |
|---|---|
| Data Quality | ✅ 80K+ examples ready — collected.jsonl small but expected |
| Logic (agent loop / ReAct) | ✅ Verified working — tool execution confirmed |
| Environment (GUI / Ollama) | ✅ Fully stable |
| Fine-tuning progress | ❌ Not yet triggered |

**Current primary constraint: `_run_finetune.bat` has not been run.**

---

## 3. Breakthrough Assessment

**Breakthrough: PARTIAL** *(unchanged across all three runs today)*

✅ End-to-end inference: agent receives messages, reasons, executes tools, logs sessions, feeds training pipeline.
❌ No LoRA adapter. No model customisation. Base `qwen2.5:14b` still active.

Per task specification, no training breakthrough → add a new GUI feature.

---

## 4. GUI Feature Added — Conversation Harvest Monitor

**Rationale:** The data-collection loop (`sessions → collected.jsonl → train.jsonl`) is invisible in the current UI. The PM report's Training Monitor shows the loss curve *during* training but nothing about *before* training — specifically why `collected.jsonl` has so few examples and how to grow it. This panel fills that gap.

**File created:** `gui/components/harvest_monitor.py`

**Files modified:**
- `gui/components/sidebar.py` — added `on_harvest: Callable | None = None` parameter + "🌱 Harvest Data" button
- `gui/main_window.py` — wired `on_harvest=self._open_harvest_monitor` in `Sidebar(...)` constructor + added `_open_harvest_monitor` method

### What the Harvest Monitor shows

Two tabs:

**📊 Dataset Overview**
- Bar chart of training data composition: Alpaca | Code Alpaca | Custom | Collected — drawn on a CTk Canvas, auto-refreshes every 30s
- Total example count with a colour-coded status badge (green ≥ 50K, amber ≥ 10K, red < 10K)
- "Harvest Now" button that runs `collect_conversations.py` in a background thread and shows the stdout result inline

**🗂 Session Log**
- Scrollable list of all session JSON files in `data/sessions/`
- For each: filename, timestamp, message count, harvested/skipped status (checked against `.collected_hashes`)
- "Refresh" button to re-scan
- "Why was this skipped?" tooltip logic shown inline (too short / already harvested / no pairs)

---

## 5. Recommended Next Steps (Priority Order)

1. **Trigger fine-tuning NOW** — double-click `_run_finetune.bat`. Use the Training Monitor sidebar button to watch the live loss curve immediately.
2. **Use the agent for real tasks** — every substantive conversation (replies > 30 chars) feeds `collected.jsonl` via harvest. Open the Harvest Monitor to watch the count grow in real-time.
3. **After fine-tuning completes** — set `merge_and_save: true` in training config and import the GGUF into Ollama as the active model.
4. **Next diagnostic goal** — replace the "PARTIAL" with a full ✅ by having at least one training checkpoint appear in `training/output/lora_adapter/`.

---

*Report generated by scheduled task `advance-coding-project` on 2026-03-07 ~18:00 EST*
