"""
document_tools.py
─────────────────
Document and image creation tools for the agent.

Adds these tools automatically when imported:
  create_word_document   — Write a .docx file
  create_markdown_file   — Write a .md file
  create_pdf_from_text   — Write a simple .pdf
  generate_image         — Create an image via local Stable Diffusion
                           (falls back to a placeholder if SD not available)

To add a new document tool:
  1. Define your function
  2. Decorate with @tool(...)
  3. It's live — no other files to touch.

Dependencies:
  pip install python-docx fpdf2 pillow
  (Stable Diffusion: diffusers torch — heavy; optional)
"""

from __future__ import annotations

import logging
from pathlib import Path

from core.tools.tool_registry import tool

logger = logging.getLogger(__name__)

# ── create_word_document ──────────────────────────────────────

@tool(
    name="create_word_document",
    description=(
        "Creates a Microsoft Word (.docx) document with the given content. "
        "Supports headings, paragraphs, and bullet lists using simple markdown-like "
        "formatting: lines starting with '# ' become headings, '- ' become bullets."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Full file path to save the .docx, e.g. C:/Users/Lewis/report.docx",
            },
            "title": {
                "type": "string",
                "description": "Document title (shown as a large heading at the top).",
            },
            "content": {
                "type": "string",
                "description": (
                    "Document body. Use '# Heading' for section headings, "
                    "'## Subheading' for sub-sections, '- item' for bullet points, "
                    "and plain text for paragraphs."
                ),
            },
        },
        "required": ["path", "content"],
    },
)
def create_word_document(args: dict) -> str:
    path    = args.get("path", "")
    title   = args.get("title", "")
    content = args.get("content", "")

    if not path:
        return "[ToolError] No path specified."

    try:
        from docx import Document
        from docx.shared import Pt
    except ImportError:
        return (
            "[ToolError] python-docx not installed. "
            "Run in the .venv: pip install python-docx"
        )

    try:
        doc = Document()

        if title:
            doc.add_heading(title, level=0)

        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("## "):
                doc.add_heading(stripped[3:], level=2)
            elif stripped.startswith("# "):
                doc.add_heading(stripped[2:], level=1)
            elif stripped.startswith("- ") or stripped.startswith("* "):
                doc.add_paragraph(stripped[2:], style="List Bullet")
            elif stripped == "":
                pass   # skip blank lines (paragraph breaks are natural)
            else:
                doc.add_paragraph(stripped)

        out_path = Path(path).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(out_path))
        return f"Word document saved: {out_path}"
    except Exception as exc:
        return f"[ToolError] create_word_document: {exc}"


# ── create_markdown_file ──────────────────────────────────────

@tool(
    name="create_markdown_file",
    description=(
        "Writes a Markdown (.md) file with the given content. "
        "Use for notes, reports, README files, etc."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path":    {"type": "string", "description": "Full path to the .md file."},
            "content": {"type": "string", "description": "Markdown content to write."},
        },
        "required": ["path", "content"],
    },
)
def create_markdown_file(args: dict) -> str:
    path    = args.get("path", "")
    content = args.get("content", "")
    if not path:
        return "[ToolError] No path specified."
    try:
        out_path = Path(path).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")
        return f"Markdown file saved: {out_path} ({len(content):,} chars)"
    except Exception as exc:
        return f"[ToolError] create_markdown_file: {exc}"


# ── create_pdf_from_text ──────────────────────────────────────

@tool(
    name="create_pdf_from_text",
    description=(
        "Creates a simple PDF file from plain text. "
        "Good for reports, summaries, or any text that should be shared as a PDF."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path":    {"type": "string", "description": "Full path for the output .pdf file."},
            "title":   {"type": "string", "description": "Optional title printed at the top."},
            "content": {"type": "string", "description": "Text content of the document."},
        },
        "required": ["path", "content"],
    },
)
def create_pdf_from_text(args: dict) -> str:
    path    = args.get("path", "")
    title   = args.get("title", "")
    content = args.get("content", "")
    if not path:
        return "[ToolError] No path specified."

    try:
        from fpdf import FPDF
    except ImportError:
        return (
            "[ToolError] fpdf2 not installed. "
            "Run: pip install fpdf2"
        )

    try:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.set_margins(20, 20, 20)

        if title:
            pdf.set_font("Helvetica", "B", 16)
            pdf.multi_cell(0, 10, title, align="C")
            pdf.ln(4)

        pdf.set_font("Helvetica", size=11)
        for line in content.splitlines():
            pdf.multi_cell(0, 7, line or " ")

        out_path = Path(path).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pdf.output(str(out_path))
        return f"PDF saved: {out_path}"
    except Exception as exc:
        return f"[ToolError] create_pdf_from_text: {exc}"


# ── generate_image ────────────────────────────────────────────

@tool(
    name="generate_image",
    description=(
        "Generates an image from a text description using local Stable Diffusion. "
        "Requires the 'diffusers' library and a GPU. "
        "Falls back to a labeled placeholder image if Stable Diffusion is unavailable."
    ),
    parameters={
        "type": "object",
        "properties": {
            "prompt":      {"type": "string",  "description": "Detailed description of the image."},
            "save_path":   {"type": "string",  "description": "Where to save the PNG."},
            "width":       {"type": "integer", "description": "Image width in pixels (default 512)."},
            "height":      {"type": "integer", "description": "Image height in pixels (default 512)."},
            "steps":       {"type": "integer", "description": "Diffusion steps (default 20, more = better quality)."},
            "model_id":    {"type": "string",  "description": "HuggingFace model ID (default: stabilityai/stable-diffusion-2-1)."},
        },
        "required": ["prompt", "save_path"],
    },
)
def generate_image(args: dict) -> str:
    prompt    = args.get("prompt", "")
    save_path = args.get("save_path", "")
    width     = args.get("width",  512)
    height    = args.get("height", 512)
    steps     = args.get("steps",  20)
    model_id  = args.get("model_id", "stabilityai/stable-diffusion-2-1")

    if not prompt:
        return "[ToolError] No prompt provided."
    if not save_path:
        return "[ToolError] No save_path provided."

    out_path = Path(save_path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import torch
        from diffusers import StableDiffusionPipeline

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Generating image on %s: %s", device, prompt[:60])

        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device)
        pipe.safety_checker = None   # Local use — disable NSFW filter

        image = pipe(
            prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
        ).images[0]

        image.save(str(out_path))
        return f"Image generated and saved: {out_path}"

    except ImportError:
        # Stable Diffusion not installed — create a placeholder
        return _make_placeholder_image(prompt, out_path, width, height)
    except Exception as exc:
        logger.warning("Stable Diffusion failed: %s — using placeholder", exc)
        return _make_placeholder_image(prompt, out_path, width, height)


def _make_placeholder_image(
    prompt: str, out_path: Path, width: int, height: int
) -> str:
    """Create a simple labelled placeholder when SD is unavailable."""
    try:
        from PIL import Image, ImageDraw
        img  = Image.new("RGB", (width, height), color=(30, 30, 40))
        draw = ImageDraw.Draw(img)
        draw.rectangle([10, 10, width-10, height-10], outline=(74, 158, 255), width=2)
        draw.text((20, 20), "Image Placeholder", fill=(240, 240, 240))
        draw.text((20, 50), f"Prompt: {prompt[:60]}", fill=(136, 136, 136))
        draw.text((20, 80),
                  "Install diffusers + torch for real generation",
                  fill=(136, 136, 136))
        img.save(str(out_path))
        return (
            f"Placeholder image saved: {out_path}\n"
            "To enable real image generation, run:\n"
            "  pip install diffusers transformers accelerate\n"
            "in your .venv_train environment."
        )
    except ImportError:
        return (
            "[ToolError] Neither diffusers nor Pillow is installed. "
            "Run: pip install pillow diffusers transformers"
        )
    except Exception as exc:
        return f"[ToolError] generate_image placeholder failed: {exc}"


logger.debug("document_tools: registered create_word_document, create_markdown_file, "
             "create_pdf_from_text, generate_image.")
