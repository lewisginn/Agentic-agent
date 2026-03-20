"""
styles.py
─────────
Single source of truth for every color, font, layout constant, and
animation timing used in the LocalAgent GUI.

HOW TO USE
──────────
  from gui.assets.styles import DARK, LIGHT, FONTS, LAYOUT, ANIMATION

  # Inside a component, receive the active theme dict and look up keys:
  fg = theme["bg_app"]          # KeyError-safe with dict[]
  fg = theme.get("bg_app")      # Returns None if missing

To add a new color: add it here in BOTH DARK and LIGHT, then reference
it by key in your component.  Never hard-code a hex string elsewhere.

NOTE: tkinter does NOT support 8-digit hex colors (#RRGGBBAA).
      Use only 3-digit (#RGB) or 6-digit (#RRGGBB) hex values.
"""

# ── Color Palette (Dark Mode) ─────────────────────────────────
DARK: dict[str, str] = {
    # ── Backgrounds ──────────────────────────────────────────
    "bg_app":           "#0d0d0d",   # Root window
    "bg_sidebar":       "#141414",   # Sidebar panel
    "bg_main":          "#111111",   # Main chat area
    "bg_chat":          "#161616",   # Chat scrollable region
    "bg_input":         "#1a1a1a",   # Message input box
    "bg_header":        "#0d0d0d",   # Top header bar

    # ── Surfaces / Cards ─────────────────────────────────────
    "surface":          "#1e1e1e",
    "surface_hover":    "#252525",
    "surface_active":   "#2a2a2a",

    # ── Overlays (solid — tkinter has no alpha support) ───────
    "overlay_dark":     "#0a0a0a",   # Drop-zone / modal backdrop
    "overlay_medium":   "#111111",   # Lighter backdrop

    # ── Message bubbles ───────────────────────────────────────
    "bubble_user":      "#1c3a5e",   # User message — deep blue
    "bubble_agent":     "#1a1a1a",   # Agent message — dark surface
    "bubble_tool":      "#1a2d1a",   # Tool result — dark green tint
    "bubble_think":     "#2a1f0a",   # Thought — amber tint
    "bubble_error":     "#2d1a1a",   # Error — red tint

    # ── Text ─────────────────────────────────────────────────
    "text_primary":     "#f0f0f0",
    "text_secondary":   "#888888",
    "text_muted":       "#555555",
    "text_user":        "#e8f4fd",
    "text_agent":       "#f0f0f0",
    "text_tool":        "#7ec89e",
    "text_think":       "#f0c070",
    "text_error":       "#f08080",
    "text_timestamp":   "#444444",

    # ── Accents ───────────────────────────────────────────────
    "accent":           "#4a9eff",   # Primary blue
    "accent_hover":     "#69b3ff",
    "accent_dim":       "#1e3d6e",
    "success":          "#4caf50",
    "success_hover":    "#388e3c",
    "warning":          "#ff9800",
    "warning_hover":    "#e68900",
    "danger":           "#f44336",
    "danger_hover":     "#c62828",

    # ── Status indicator dots ─────────────────────────────────
    "status_idle":      "#555555",
    "status_thinking":  "#4a9eff",
    "status_tool":      "#ff9800",
    "status_done":      "#4caf50",
    "status_error":     "#f44336",
    "status_searching": "#b39ddb",   # Purple — web search
    "status_loading":   "#80cbc4",   # Teal  — model loading

    # ── Borders ───────────────────────────────────────────────
    "border":           "#2a2a2a",
    "border_focus":     "#4a9eff",

    # ── Scrollbar ─────────────────────────────────────────────
    "scrollbar":        "#2a2a2a",
    "scrollbar_hover":  "#3a3a3a",

    # ── Interactive controls ──────────────────────────────────
    "btn_disabled_fg":  "#1a3a1a",   # Disabled launch button background
    "btn_disabled_text":"#3a6a3a",   # Disabled launch button text
}

# ── Color Palette (Light Mode) ────────────────────────────────
LIGHT: dict[str, str] = {
    # ── Backgrounds ──────────────────────────────────────────
    "bg_app":           "#f5f5f5",
    "bg_sidebar":       "#eeeeee",
    "bg_main":          "#ffffff",
    "bg_chat":          "#f8f8f8",
    "bg_input":         "#ffffff",
    "bg_header":        "#eeeeee",

    # ── Surfaces / Cards ─────────────────────────────────────
    "surface":          "#ffffff",
    "surface_hover":    "#f0f0f0",
    "surface_active":   "#e8e8e8",

    # ── Overlays ─────────────────────────────────────────────
    "overlay_dark":     "#cccccc",
    "overlay_medium":   "#dddddd",

    # ── Message bubbles ───────────────────────────────────────
    "bubble_user":      "#d0e8ff",
    "bubble_agent":     "#f0f0f0",
    "bubble_tool":      "#e6f4ea",
    "bubble_think":     "#fff8e1",
    "bubble_error":     "#fce8e8",

    # ── Text ─────────────────────────────────────────────────
    "text_primary":     "#1a1a1a",
    "text_secondary":   "#666666",
    "text_muted":       "#999999",
    "text_user":        "#1a3a5e",
    "text_agent":       "#1a1a1a",
    "text_tool":        "#2e7d32",
    "text_think":       "#e65100",
    "text_error":       "#c62828",
    "text_timestamp":   "#aaaaaa",

    # ── Accents ───────────────────────────────────────────────
    "accent":           "#1a73e8",
    "accent_hover":     "#1557b0",
    "accent_dim":       "#d2e3fc",
    "success":          "#2e7d32",
    "success_hover":    "#1b5e20",
    "warning":          "#e65100",
    "warning_hover":    "#bf360c",
    "danger":           "#c62828",
    "danger_hover":     "#b71c1c",

    # ── Status indicator dots ─────────────────────────────────
    "status_idle":      "#aaaaaa",
    "status_thinking":  "#1a73e8",
    "status_tool":      "#e65100",
    "status_done":      "#2e7d32",
    "status_error":     "#c62828",
    "status_searching": "#7b1fa2",
    "status_loading":   "#00796b",

    # ── Borders ───────────────────────────────────────────────
    "border":           "#dddddd",
    "border_focus":     "#1a73e8",

    # ── Scrollbar ─────────────────────────────────────────────
    "scrollbar":        "#cccccc",
    "scrollbar_hover":  "#aaaaaa",

    # ── Interactive controls ──────────────────────────────────
    "btn_disabled_fg":  "#d0e8d0",
    "btn_disabled_text":"#5a8a5a",
}

# ── Typography ────────────────────────────────────────────────
FONTS: dict[str, object] = {
    "family":       "Segoe UI",
    "family_mono":  "Consolas",
    "size_xs":       9,
    "size_sm":      11,
    "size_base":    12,
    "size_md":      13,
    "size_lg":      15,
    "size_xl":      18,
    "size_2xl":     22,
    "size_title":   28,
}

# ── Layout ────────────────────────────────────────────────────
LAYOUT: dict[str, int] = {
    "sidebar_width":        260,
    "sidebar_min_width":     56,   # Collapsed icon-only state
    "header_height":         52,
    "input_height":         100,
    "status_bar_height":     28,
    "message_padding_x":     16,
    "message_padding_y":      8,
    "bubble_corner_radius":  16,
    "bubble_max_width":     680,
    "avatar_size":           28,
}

# ── Animations ────────────────────────────────────────────────
ANIMATION: dict[str, int] = {
    "sidebar_ms":      180,   # Sidebar slide duration (ms)
    "typing_delay_ms":   5,   # ms between streamed tokens
}
