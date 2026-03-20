"""
apply_patches.py
────────────────
Run this ONCE from inside your LocalAgent repo to safely apply
all changes without overwriting your existing files.

Usage:
    cd path\\to\\LocalAgent
    python apply_patches.py
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OK   = "  [OK]"
SKIP = "  [SKIP]"
FAIL = "  [FAIL]"

errors = []


def patch_file(rel_path: str, replacements: list[tuple[str, str]], label: str):
    """Apply a list of (old, new) string replacements to a file."""
    p = ROOT / rel_path
    if not p.exists():
        print(f"{FAIL} {label}: file not found at {p}")
        errors.append(f"{label}: file not found")
        return

    src = p.read_text(encoding="utf-8")
    original = src

    for old, new in replacements:
        if old in src:
            src = src.replace(old, new, 1)
        elif new in src:
            pass   # already patched — skip silently
        else:
            print(f"{SKIP} {label}: could not find replacement target (already applied or different version)")
            return

    if src == original:
        print(f"{SKIP} {label}: no changes needed (already patched)")
        return

    # Backup
    bak = p.with_suffix(p.suffix + ".bak")
    bak.write_text(original, encoding="utf-8")

    p.write_text(src, encoding="utf-8")
    print(f"{OK}  {label}: patched ({bak.name} backup created)")


# ══════════════════════════════════════════════════════════════
# Patch 1 — core/agent_loop.py
#   Add system_override parameter to __init__
# ══════════════════════════════════════════════════════════════

patch_file(
    "core/agent_loop.py",
    [
        # ── Change 1: add parameter + attribute ───────────────
        (
            """\
    def __init__(
        self,
        tool_registry: ToolRegistry,
        llm_client: LLMClient,
        memory: ConversationMemory,
        rag_retriever=None,
    ) -> None:
        self._tools     = tool_registry
        self._llm       = llm_client
        self._memory    = memory
        self._rag       = rag_retriever
        self._cfg       = get_config()
        self._running   = threading.Event()""",
            """\
    def __init__(
        self,
        tool_registry: ToolRegistry,
        llm_client: LLMClient,
        memory: ConversationMemory,
        rag_retriever=None,
        system_override: str | None = None,
    ) -> None:
        self._tools           = tool_registry
        self._llm             = llm_client
        self._memory          = memory
        self._rag             = rag_retriever
        self._cfg             = get_config()
        self._running         = threading.Event()
        self._system_override = system_override""",
        ),
    ],
    "agent_loop.py — add system_override param",
)

# ── Change 2: inject system_override into system prompt ──────
patch_file(
    "core/agent_loop.py",
    [
        (
            """\
        system_prompt = _REACT_SYSTEM_TEMPLATE.format(
            persona=persona,
            tool_descriptions=tool_descs,
            rag_context=rag_context or "No relevant documents found.",
            max_iterations=max_iter,
        )""",
            """\
        system_prompt = _REACT_SYSTEM_TEMPLATE.format(
            persona=persona,
            tool_descriptions=tool_descs,
            rag_context=rag_context or "No relevant documents found.",
            max_iterations=max_iter,
        )
        # Workspace / caller-provided context injected at the top
        if self._system_override:
            system_prompt = self._system_override.strip() + "\\n\\n---\\n\\n" + system_prompt""",
        ),
    ],
    "agent_loop.py — inject system_override into prompt",
)


# ══════════════════════════════════════════════════════════════
# Patch 2 — gui/components/arena_view.py
#   1. Add loop-mode attributes
#   2. Add Loop button + run counter to header
#   3. Add topic input bar to right panel
#   4. Update start_with_topic / _start_arena
#   5. Update run() finally for auto-loop
# ══════════════════════════════════════════════════════════════

patch_file(
    "gui/components/arena_view.py",
    [
        # Add loop attrs
        (
            """\
        self._arena     = AgentArena(llm_client)
        self._running   = False
        self._arena_thread: threading.Thread | None = None
        self._active_tab = "my_agents\"""",
            """\
        self._arena     = AgentArena(llm_client)
        self._running   = False
        self._loop_mode = False          # continuous auto-train mode
        self._loop_run_count = 0         # runs completed so far
        self._loop_topic: str = ""       # saved for loop restarts
        self._arena_thread: threading.Thread | None = None
        self._active_tab = "my_agents\"""",
        ),
    ],
    "arena_view.py — add loop-mode attributes",
)

patch_file(
    "gui/components/arena_view.py",
    [
        # Add Loop button + counter after stop_btn
        (
            """\
        self._stop_btn = ctk.CTkButton(
            hdr,
            text="⏹  Stop",
            width=90, height=30,
            fg_color=self._theme.get("danger", "#e53935"),
            hover_color=self._theme.get("danger_hover", "#c62828"),
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            command=self._stop_arena,
        )
        # hidden until running""",
            """\
        self._stop_btn = ctk.CTkButton(
            hdr,
            text="⏹  Stop",
            width=90, height=30,
            fg_color=self._theme.get("danger", "#e53935"),
            hover_color=self._theme.get("danger_hover", "#c62828"),
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            command=self._stop_arena,
        )
        # hidden until running

        # 🔁 Loop / continuous training toggle
        self._loop_btn = ctk.CTkButton(
            hdr,
            text="🔁 Loop",
            width=82, height=30,
            fg_color=self._theme.get("surface", "#1e1e1e"),
            hover_color=self._theme.get("surface_hover", "#252525"),
            text_color=self._theme.get("text_muted", "#555555"),
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            corner_radius=14,
            command=self._toggle_loop,
        )
        self._loop_btn.grid(row=0, column=3, padx=(0, 4), pady=6)

        # Run counter (shown during loop mode)
        self._run_count_lbl = ctk.CTkLabel(
            hdr, text="",
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=self._theme.get("text_muted", "#555555"),
        )
        self._run_count_lbl.grid(row=0, column=4, padx=(0, 12), pady=6)""",
        ),
    ],
    "arena_view.py — add Loop button to header",
)

patch_file(
    "gui/components/arena_view.py",
    [
        # Replace right panel to add topic input bar and fix row numbers
        (
            """\
        # ── Right: conversation feed ──────────────────────────
        right = ctk.CTkFrame(
            self, fg_color=self._theme.get("bg_chat", "#161616"), corner_radius=0
        )
        right.grid(row=1, column=1, sticky="nsew")
        right.grid_rowconfigure(0, weight=1)
        right.grid_columnconfigure(0, weight=1)

        self._feed = ctk.CTkScrollableFrame(
            right, fg_color=self._theme.get("bg_chat", "#161616"), corner_radius=0
        )
        self._feed.grid(row=0, column=0, sticky="nsew")
        self._feed.grid_columnconfigure(0, weight=1)
        self._feed_row = 0
        self._last_round = 0

        # Synthesis section
        synth_hdr = ctk.CTkFrame(
            right, fg_color=self._theme.get("surface", "#1e1e1e"), corner_radius=0
        )
        synth_hdr.grid(row=1, column=0, sticky="ew")
        ctk.CTkLabel(
            synth_hdr,
            text="📋  Moderator Synthesis",
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            text_color=self._theme.get("text_secondary", "#888888"),
            anchor="w",
        ).pack(side="left", padx=12, pady=5)

        self._synth_box = ctk.CTkTextbox(
            right,
            height=110,
            fg_color=self._theme.get("surface", "#1e1e1e"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
            font=(FONTS["family"], FONTS["size_sm"]),
            wrap="word",
            border_width=0,
        )
        self._synth_box.grid(row=2, column=0, sticky="ew")
        self._synth_box.insert("1.0", "Synthesis will appear here after all rounds complete.")
        self._synth_box.configure(state="disabled")""",
            """\
        # ── Right: conversation feed ──────────────────────────
        right = ctk.CTkFrame(
            self, fg_color=self._theme.get("bg_chat", "#161616"), corner_radius=0
        )
        right.grid(row=1, column=1, sticky="nsew")
        right.grid_rowconfigure(1, weight=1)   # row 0 = topic bar, 1 = feed
        right.grid_columnconfigure(0, weight=1)

        # ── Topic input bar ───────────────────────────────────
        topic_bar = ctk.CTkFrame(
            right, fg_color=self._theme.get("bg_input", "#1a1a1a"), corner_radius=0,
            border_width=1, border_color=self._theme.get("border", "#2a2a2a"),
        )
        topic_bar.grid(row=0, column=0, sticky="ew")
        topic_bar.grid_columnconfigure(0, weight=1)

        self._topic_entry = ctk.CTkEntry(
            topic_bar,
            placeholder_text="Enter a debate topic or question, then click ▶ Start…",
            height=36,
            fg_color=self._theme.get("bg_input", "#1a1a1a"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
            placeholder_text_color=self._theme.get("text_muted", "#555555"),
            border_width=0,
            font=(FONTS["family"], FONTS["size_sm"]),
        )
        self._topic_entry.grid(row=0, column=0, sticky="ew", padx=(10, 4), pady=4)
        self._topic_entry.bind("<Return>", lambda e: self._start_arena())

        ctk.CTkButton(
            topic_bar,
            text="▶",
            width=36, height=30,
            fg_color=self._theme.get("accent", "#4a9eff"),
            hover_color=self._theme.get("accent_hover", "#357abd"),
            font=(FONTS["family"], FONTS["size_md"], "bold"),
            command=self._start_arena,
        ).grid(row=0, column=1, padx=(0, 6), pady=4)

        self._feed = ctk.CTkScrollableFrame(
            right, fg_color=self._theme.get("bg_chat", "#161616"), corner_radius=0
        )
        self._feed.grid(row=1, column=0, sticky="nsew")
        self._feed.grid_columnconfigure(0, weight=1)
        self._feed_row = 0
        self._last_round = 0

        # Synthesis section
        synth_hdr = ctk.CTkFrame(
            right, fg_color=self._theme.get("surface", "#1e1e1e"), corner_radius=0
        )
        synth_hdr.grid(row=2, column=0, sticky="ew")
        ctk.CTkLabel(
            synth_hdr,
            text="📋  Moderator Synthesis",
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            text_color=self._theme.get("text_secondary", "#888888"),
            anchor="w",
        ).pack(side="left", padx=12, pady=5)

        self._synth_box = ctk.CTkTextbox(
            right,
            height=110,
            fg_color=self._theme.get("surface", "#1e1e1e"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
            font=(FONTS["family"], FONTS["size_sm"]),
            wrap="word",
            border_width=0,
        )
        self._synth_box.grid(row=3, column=0, sticky="ew")
        self._synth_box.insert("1.0", "Synthesis will appear here after all rounds complete.")
        self._synth_box.configure(state="disabled")""",
        ),
    ],
    "arena_view.py — add topic input bar",
)

patch_file(
    "gui/components/arena_view.py",
    [
        # Rewrite start_with_topic / _start_arena
        (
            """\
    def start_with_topic(self, topic: str) -> None:
        self._start_arena(topic)

    def _start_arena(self, topic: str | None = None) -> None:
        if self._running:
            return
        if topic is None:
            topic = getattr(self, "_pending_topic", None)
        if not topic:
            return""",
            """\
    def start_with_topic(self, topic: str) -> None:
        """Called externally (e.g. main_window) with a topic string."""
        self._topic_entry.delete(0, "end")
        self._topic_entry.insert(0, topic)
        self._start_arena(topic)

    def _toggle_loop(self) -> None:
        """Toggle continuous auto-training loop mode."""
        self._loop_mode = not self._loop_mode
        t = self._theme
        if self._loop_mode:
            self._loop_btn.configure(
                fg_color=t.get("warning", "#ff9800"),
                text_color="white",
                text="🔁 Loop ON",
            )
            self._run_count_lbl.configure(text="Run 0")
        else:
            self._loop_btn.configure(
                fg_color=t.get("surface", "#1e1e1e"),
                text_color=t.get("text_muted", "#555555"),
                text="🔁 Loop",
            )
            self._run_count_lbl.configure(text="")
            self._arena.stop()

    def _start_arena(self, topic: str | None = None) -> None:
        if self._running:
            return
        if topic is None:
            topic = self._topic_entry.get().strip()
        if not topic:
            self._set_status("⚠ Enter a topic first")
            return
        self._loop_topic = topic""",
        ),
    ],
    "arena_view.py — add _toggle_loop + update _start_arena",
)

patch_file(
    "gui/components/arena_view.py",
    [
        # Update finally block for loop mode
        (
            """\
            except Exception as exc:
                self.after(0, self._add_error, str(exc))
            finally:
                self._running = False
                self.after(0, self._restore_start_btn)
                self.after(0, self._set_status, "Arena complete — ready for next topic")""",
            """\
            except Exception as exc:
                self.after(0, self._add_error, str(exc))
            finally:
                self._running = False
                self._loop_run_count += 1
                if self._loop_mode:
                    run_n = self._loop_run_count
                    self.after(0, lambda n=run_n: self._run_count_lbl.configure(
                        text=f"Run {n}"
                    ))
                    self.after(0, self._set_status,
                               f"Loop run #{self._loop_run_count} complete — restarting…")
                    self.after(3000, lambda: self._start_arena(self._loop_topic)
                               if self._loop_mode else None)
                else:
                    self.after(0, self._restore_start_btn)
                    self.after(0, self._set_status, "Arena complete — ready for next topic")""",
        ),
    ],
    "arena_view.py — auto-loop in finally block",
)

patch_file(
    "gui/components/arena_view.py",
    [
        (
            """\
    def _restore_start_btn(self) -> None:
        self._stop_btn.grid_remove()
        self._start_btn.grid(row=0, column=2, padx=(4, 4), pady=6)""",
            """\
    def _restore_start_btn(self) -> None:
        self._stop_btn.grid_remove()
        if not self._loop_mode:
            self._start_btn.grid(row=0, column=2, padx=(4, 4), pady=6)""",
        ),
    ],
    "arena_view.py — _restore_start_btn respects loop mode",
)


# ══════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════
print()
if errors:
    print(f"⚠  {len(errors)} issue(s) — check messages above.")
    for e in errors:
        print(f"   • {e}")
    sys.exit(1)
else:
    print("✅  All patches applied successfully!")
    print("    Restart LocalAgent to see the changes.")
