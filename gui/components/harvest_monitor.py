"""
harvest_monitor.py
──────────────────
Conversation Harvest Monitor for LocalAgent.

Opens as a Toplevel window.  Two tabs:

  Tab 1 — Dataset Overview
    • Bar chart of training data composition drawn on a CTk Canvas.
      Shows: Alpaca (51K) | Code Alpaca (20K) | Custom (9K) | Collected (live).
    • Total example count with a colour-coded status badge.
    • "Harvest Now" button — runs collect_conversations.py in a background
      thread and displays stdout / result count inline.
    • Auto-refreshes every 30 s while the panel is open.

  Tab 2 — Session Log
    • Scrollable list of every session JSON in data/sessions/.
    • Each row shows: filename, timestamp, message count, and whether the
      session was harvested (cross-referenced against .collected_hashes).
    • Displays an inline reason when a session was skipped (too short,
      already harvested, no user/assistant pairs).
    • "Refresh" button to re-scan on demand.

Usage (from main_window.py):
    from gui.components.harvest_monitor import HarvestMonitor
    panel = HarvestMonitor(self, self._theme)
    panel.focus()
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import customtkinter as ctk
from gui.assets.styles import FONTS

ROOT         = Path(__file__).resolve().parent.parent.parent   # …/LocalAgent
SESSIONS_DIR = ROOT / "data" / "sessions"
COLLECTED    = ROOT / "training" / "data" / "collected.jsonl"
HASHES_FILE  = ROOT / "training" / "data" / ".collected_hashes"
ALPACA       = ROOT / "training" / "data" / "alpaca.jsonl"
CODE_ALPACA  = ROOT / "training" / "data" / "code_alpaca.jsonl"
TRAIN_JSONL  = ROOT / "training" / "data" / "train.jsonl"
COLLECT_PY   = ROOT / "training" / "collect_conversations.py"

REFRESH_MS   = 30_000   # 30 seconds

# ── Quality thresholds (mirror collect_conversations.py) ──────
MIN_INSTRUCTION_LEN = 10
MIN_OUTPUT_LEN      = 30


# ── Helpers ───────────────────────────────────────────────────

def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        return sum(1 for _ in path.open(encoding="utf-8"))
    except Exception:
        return 0


def _load_hashes() -> set[str]:
    if not HASHES_FILE.exists():
        return set()
    try:
        return set(HASHES_FILE.read_text(encoding="utf-8").splitlines())
    except Exception:
        return set()


def _hash_pair(instruction: str, output: str) -> str:
    h = hashlib.sha256(f"{instruction}\x00{output}".encode()).hexdigest()
    return h[:16]


def _analyse_session(sess_file: Path, known_hashes: set[str]) -> dict:
    """
    Return analysis of a single session file.
    result keys: filename, ts, msg_count, pairs, harvested, skipped_reason
    """
    result = {
        "filename": sess_file.name,
        "ts": "",
        "msg_count": 0,
        "pairs": 0,
        "harvested": 0,
        "skipped_reason": [],
    }
    try:
        data = json.loads(sess_file.read_text(encoding="utf-8"))
    except Exception as exc:
        result["skipped_reason"].append(f"Parse error: {exc}")
        return result

    # Timestamp from filename e.g. session_1772879538.json
    try:
        ts_unix = int(sess_file.stem.split("_")[1])
        result["ts"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(ts_unix))
    except Exception:
        pass

    messages = data.get("messages", [])
    if not messages and isinstance(data, list):
        messages = data
    result["msg_count"] = len(messages)

    i = 0
    while i < len(messages) - 1:
        a, b = messages[i], messages[i + 1]
        if a.get("role") == "user" and b.get("role") == "assistant":
            result["pairs"] += 1
            instr  = a.get("content", "").strip()
            output = b.get("content", "").strip()

            if len(instr) < MIN_INSTRUCTION_LEN:
                result["skipped_reason"].append(
                    f"Pair {result['pairs']}: instruction too short ({len(instr)} chars < {MIN_INSTRUCTION_LEN})"
                )
                i += 2
                continue
            if len(output) < MIN_OUTPUT_LEN:
                result["skipped_reason"].append(
                    f"Pair {result['pairs']}: output too short ({len(output)} chars < {MIN_OUTPUT_LEN})"
                )
                i += 2
                continue

            h = _hash_pair(instr, output)
            if h in known_hashes:
                result["harvested"] += 1
            else:
                result["skipped_reason"].append(
                    f"Pair {result['pairs']}: not yet harvested — run 'Harvest Now'"
                )
            i += 2
        else:
            i += 1

    if result["pairs"] == 0 and not result["skipped_reason"]:
        result["skipped_reason"].append("No user→assistant pairs found")

    return result


def _dataset_counts() -> dict:
    return {
        "Alpaca":      _count_lines(ALPACA),
        "Code Alpaca": _count_lines(CODE_ALPACA),
        "Custom":      _count_lines(TRAIN_JSONL),
        "Collected":   _count_lines(COLLECTED),
    }


# ── Main Panel ────────────────────────────────────────────────

class HarvestMonitor(ctk.CTkToplevel):
    """Conversation harvest & dataset composition viewer."""

    def __init__(self, parent, theme: dict):
        super().__init__(parent)
        self._theme   = theme
        self._running = True

        self.title("🌱  Conversation Harvest Monitor")
        self.geometry("760x540")
        self.minsize(660, 460)
        self.configure(fg_color=theme.get("bg_app", "#0d0d0d"))
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        self._start_refresh_loop()

    # ── Build ─────────────────────────────────────────────────

    def _build_ui(self):
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # Header
        hdr = ctk.CTkFrame(self, fg_color=self._theme.get("bg_header", "#0d0d0d"),
                           corner_radius=0, height=48)
        hdr.grid(row=0, column=0, sticky="ew")
        ctk.CTkLabel(
            hdr,
            text="🌱  Conversation Harvest Monitor",
            font=(FONTS["family"], FONTS["size_lg"], "bold"),
            text_color=self._theme.get("accent", "#4a9eff"),
        ).grid(row=0, column=0, padx=16, pady=10, sticky="w")

        # Tabs
        self._tabs = ctk.CTkTabview(
            self,
            fg_color=self._theme.get("bg_sidebar", "#141414"),
            segmented_button_fg_color=self._theme.get("surface", "#1e1e1e"),
            segmented_button_selected_color=self._theme.get("accent", "#4a9eff"),
            segmented_button_unselected_color=self._theme.get("surface", "#1e1e1e"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
            corner_radius=8,
        )
        self._tabs.grid(row=1, column=0, sticky="nsew", padx=12, pady=(6, 0))

        for tab_name in ("📊 Dataset Overview", "🗂 Session Log"):
            self._tabs.add(tab_name)

        self._build_overview_tab()
        self._build_session_tab()

        # Footer
        foot = ctk.CTkFrame(self, fg_color="transparent", height=44)
        foot.grid(row=2, column=0, sticky="ew", padx=12, pady=6)
        foot.grid_columnconfigure(0, weight=1)
        self._status_lbl = ctk.CTkLabel(
            foot, text="Loading…",
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=self._theme.get("text_muted", "#555555"),
        )
        self._status_lbl.grid(row=0, column=0, sticky="w")
        ctk.CTkButton(
            foot, text="Refresh Now", width=110, height=30,
            fg_color=self._theme.get("surface", "#1e1e1e"),
            hover_color=self._theme.get("surface_hover", "#2a2a2a"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
            command=self._refresh,
        ).grid(row=0, column=1, padx=(6, 0))

    # ── Overview Tab ──────────────────────────────────────────

    def _build_overview_tab(self):
        tab = self._tabs.tab("📊 Dataset Overview")
        tab.grid_rowconfigure(0, weight=1)
        tab.grid_columnconfigure(0, weight=1)

        # Canvas for bar chart
        self._chart = ctk.CTkCanvas(
            tab,
            bg=self._theme.get("bg_sidebar", "#141414"),
            highlightthickness=0,
        )
        self._chart.grid(row=0, column=0, sticky="nsew", padx=8, pady=(8, 4))
        self._chart.bind("<Configure>", lambda _: self._draw_chart())

        # Stats row + harvest button
        bottom = ctk.CTkFrame(tab, fg_color="transparent")
        bottom.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 6))
        bottom.grid_columnconfigure(0, weight=1)

        self._total_lbl = ctk.CTkLabel(
            bottom, text="—",
            font=(FONTS["family"], FONTS["size_base"], "bold"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
        )
        self._total_lbl.grid(row=0, column=0, sticky="w")

        self._harvest_btn = ctk.CTkButton(
            bottom,
            text="🌱  Harvest Now",
            width=130, height=32,
            fg_color=self._theme.get("accent", "#4a9eff"),
            hover_color=self._theme.get("accent_hover", "#3a8eef"),
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            command=self._run_harvest,
        )
        self._harvest_btn.grid(row=0, column=1, padx=(8, 0))

        self._harvest_result = ctk.CTkLabel(
            bottom, text="",
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=self._theme.get("text_muted", "#555555"),
        )
        self._harvest_result.grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 0))

        # Store current counts for drawing
        self._counts: dict = {}

    def _draw_chart(self):
        c = self._chart
        c.delete("all")
        W = c.winfo_width()
        H = c.winfo_height()
        if W < 40 or H < 40 or not self._counts:
            return

        counts = self._counts
        labels = list(counts.keys())
        values = list(counts.values())
        max_v  = max(values) or 1

        BAR_COLORS = [
            self._theme.get("accent", "#4a9eff"),
            "#7c6fcd",
            "#52c47a",
            "#e0a832",
        ]
        PAD_L, PAD_R = 64, 20
        PAD_T, PAD_B = 20, 52
        n     = len(labels)
        gap   = 10
        total_w = W - PAD_L - PAD_R
        bar_w = (total_w - gap * (n - 1)) / n
        bg    = self._theme.get("bg_sidebar", "#141414")
        txt   = self._theme.get("text_secondary", "#888888")
        muted = self._theme.get("text_muted", "#555555")
        font  = (FONTS["family"], 9)

        # Y-axis grid
        for i in range(5):
            y   = PAD_T + i * (H - PAD_T - PAD_B) / 4
            yv  = int(max_v * (1 - i / 4))
            c.create_line(PAD_L, y, W - PAD_R, y, fill=muted, dash=(3, 5))
            label = f"{yv // 1000}K" if yv >= 1000 else str(yv)
            c.create_text(PAD_L - 6, y, text=label, anchor="e", fill=txt, font=font)

        # Bars
        for idx, (label, value) in enumerate(zip(labels, values)):
            x0 = PAD_L + idx * (bar_w + gap)
            x1 = x0 + bar_w
            if value > 0:
                bar_h  = (value / max_v) * (H - PAD_T - PAD_B)
                y_top  = H - PAD_B - bar_h
                color  = BAR_COLORS[idx % len(BAR_COLORS)]
                c.create_rectangle(x0, y_top, x1, H - PAD_B, fill=color, outline="")
                # Value label on bar
                val_str = f"{value // 1000}K" if value >= 1000 else str(value)
                c.create_text(
                    (x0 + x1) / 2, max(y_top - 8, PAD_T),
                    text=val_str, fill=txt, font=font,
                )
            else:
                c.create_rectangle(x0, H - PAD_B - 2, x1, H - PAD_B,
                                   fill=muted, outline="")

            # X-axis label
            c.create_text(
                (x0 + x1) / 2, H - PAD_B + 14,
                text=label, fill=txt, font=font,
            )

        # X axis line
        c.create_line(PAD_L, H - PAD_B, W - PAD_R, H - PAD_B, fill=txt, width=1)

    def _update_overview(self, counts: dict):
        self._counts = counts
        self._draw_chart()
        total = sum(counts.values())
        if total >= 50_000:
            badge_color = "#52c47a"
            badge = f"✅ {total:,} total examples — ready for fine-tuning"
        elif total >= 10_000:
            badge_color = "#e0a832"
            badge = f"⚠ {total:,} total examples — marginal (50K+ recommended)"
        else:
            badge_color = "#e05252"
            badge = f"❌ {total:,} total examples — too few"
        self._total_lbl.configure(text=badge, text_color=badge_color)

    def _run_harvest(self):
        self._harvest_btn.configure(state="disabled", text="⏳  Running…")
        self._harvest_result.configure(text="Running collect_conversations.py…")

        def _run():
            try:
                result = subprocess.run(
                    [sys.executable, str(COLLECT_PY)],
                    capture_output=True, text=True, timeout=30, cwd=str(ROOT),
                )
                output = (result.stdout + result.stderr).strip()
                # Extract "Added N new training examples" if present
                import re
                m = re.search(r"Added (\d+) new", output)
                if m:
                    n = int(m.group(1))
                    msg = f"✅ Harvested {n} new example{'s' if n != 1 else ''}."
                    if n == 0:
                        msg = "ℹ No new examples — all sessions already harvested."
                else:
                    msg = f"Done. {output[:120]}" if output else "Done."
                self.after(0, lambda: self._harvest_result.configure(text=msg))
                self.after(0, self._refresh)
            except Exception as exc:
                self.after(0, lambda: self._harvest_result.configure(
                    text=f"❌ Error: {exc}"
                ))
            finally:
                self.after(0, lambda: self._harvest_btn.configure(
                    state="normal", text="🌱  Harvest Now"
                ))

        threading.Thread(target=_run, daemon=True).start()

    # ── Session Log Tab ───────────────────────────────────────

    def _build_session_tab(self):
        tab = self._tabs.tab("🗂 Session Log")
        tab.grid_rowconfigure(1, weight=1)
        tab.grid_columnconfigure(0, weight=1)

        # Header row
        hdr_frame = ctk.CTkFrame(tab, fg_color="transparent")
        hdr_frame.grid(row=0, column=0, sticky="ew", padx=8, pady=(10, 4))
        hdr_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            hdr_frame,
            text="Sessions in data/sessions/ — cross-referenced against .collected_hashes",
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=self._theme.get("text_muted", "#555555"),
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            hdr_frame, text="↺ Refresh", width=80, height=26,
            fg_color=self._theme.get("surface", "#1e1e1e"),
            hover_color=self._theme.get("surface_hover", "#2a2a2a"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
            font=(FONTS["family"], FONTS["size_xs"]),
            command=self._refresh_session_list,
        ).grid(row=0, column=1, padx=(8, 0))

        # Scrollable session list
        self._sess_scroll = ctk.CTkScrollableFrame(
            tab, fg_color="transparent",
        )
        self._sess_scroll.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))
        self._sess_scroll.grid_columnconfigure(0, weight=1)

    def _refresh_session_list(self):
        # Clear existing widgets
        for w in self._sess_scroll.winfo_children():
            w.destroy()

        session_files = sorted(SESSIONS_DIR.glob("*.json")) if SESSIONS_DIR.exists() else []
        known_hashes  = _load_hashes()

        if not session_files:
            ctk.CTkLabel(
                self._sess_scroll,
                text="No session files found in data/sessions/",
                font=(FONTS["family"], FONTS["size_sm"]),
                text_color=self._theme.get("text_muted", "#555555"),
            ).grid(row=0, column=0, pady=20)
            return

        for i, sf in enumerate(reversed(session_files)):
            info = _analyse_session(sf, known_hashes)
            self._render_session_row(i, info)

    def _render_session_row(self, idx: int, info: dict):
        harvested    = info["harvested"]
        pairs        = info["pairs"]
        skip_reasons = info["skipped_reason"]

        if harvested > 0 and not skip_reasons:
            icon  = "✅"
            color = "#52c47a"
            state = f"{harvested}/{pairs} pair(s) harvested"
        elif harvested > 0 and skip_reasons:
            icon  = "⚠"
            color = "#e0a832"
            state = f"{harvested} harvested, {len(skip_reasons)} skipped"
        elif pairs > 0:
            icon  = "⏳"
            color = "#e0a832"
            state = f"{pairs} pair(s) — pending harvest"
        else:
            icon  = "○"
            color = self._theme.get("text_muted", "#555555")
            state = "No harvestable pairs"

        row = ctk.CTkFrame(
            self._sess_scroll,
            fg_color=self._theme.get("surface", "#1e1e1e"),
            corner_radius=8,
        )
        row.grid(row=idx, column=0, sticky="ew", padx=4, pady=3)
        row.grid_columnconfigure(1, weight=1)

        # Icon
        ctk.CTkLabel(
            row, text=icon, width=28,
            font=(FONTS["family"], FONTS["size_base"]),
            text_color=color,
        ).grid(row=0, column=0, padx=(10, 4), pady=(8, 4), sticky="w")

        # Filename + timestamp
        name_frame = ctk.CTkFrame(row, fg_color="transparent")
        name_frame.grid(row=0, column=1, sticky="ew", pady=(8, 4))
        name_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            name_frame, text=info["filename"],
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        ts_str = f"{info['ts']}  •  {info['msg_count']} message(s)" if info["ts"] else f"{info['msg_count']} message(s)"
        ctk.CTkLabel(
            name_frame, text=ts_str,
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=self._theme.get("text_muted", "#555555"),
            anchor="w",
        ).grid(row=1, column=0, sticky="w")

        # Status badge
        ctk.CTkLabel(
            row, text=state,
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=color,
            width=180, anchor="e",
        ).grid(row=0, column=2, padx=(4, 12), pady=(8, 4), sticky="e")

        # Skip reasons (if any)
        if skip_reasons:
            reasons_text = "\n".join(f"  • {r}" for r in skip_reasons[:5])
            if len(skip_reasons) > 5:
                reasons_text += f"\n  … (+{len(skip_reasons) - 5} more)"
            ctk.CTkLabel(
                row, text=reasons_text,
                font=(FONTS["family"], 9),
                text_color=self._theme.get("text_muted", "#555555"),
                anchor="w", justify="left",
            ).grid(row=1, column=0, columnspan=3, padx=(10, 10), pady=(0, 8), sticky="w")

    # ── Refresh cycle ─────────────────────────────────────────

    def _refresh(self):
        counts = _dataset_counts()
        self._update_overview(counts)
        self._refresh_session_list()
        ts  = time.strftime("%H:%M:%S")
        tot = sum(counts.values())
        self._status_lbl.configure(
            text=f"Last refreshed {ts} — {tot:,} total training examples"
        )

    def _start_refresh_loop(self):
        self._refresh()

        def _loop():
            while self._running:
                time.sleep(REFRESH_MS / 1000)
                if self._running:
                    try:
                        self.after(0, self._refresh)
                    except Exception:
                        break

        threading.Thread(target=_loop, daemon=True).start()

    # ── Close ─────────────────────────────────────────────────

    def _on_close(self):
        self._running = False
        self.destroy()
