"""Report helpers for the BI Assistant: saved insights, report folder, PDF export."""

import os
import re
import tempfile
from pathlib import Path

from fpdf import FPDF

# <repo root>/reports, no matter which directory the code is run from.
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def load_insights(insight_path):
    """Return the saved insights text, or a friendly placeholder if the file is missing."""
    try:
        return Path(insight_path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return "*No insights found. Please generate insights using the Gemini API and save to `insights.txt`.*"


def ensure_report_folder(path=None):
    """Create the reports folder if needed and return its path.

    With no argument it uses ``<repo root>/reports``, which is the same folder the
    notebooks reached with ``../reports``, but it now works from any directory.
    """
    folder = Path(path) if path else REPORTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    return str(folder)


# --------------------------------------------------------------------------- #
# PDF export
# --------------------------------------------------------------------------- #
_PDF_REPLACEMENTS = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2022": "-", "\u2026": "...",
}


def pdf_safe(text: str) -> str:
    """Strip markdown and make text safe for the PDF's built-in Latin-1 font."""
    for old, new in _PDF_REPLACEMENTS.items():
        text = text.replace(old, new)
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    text = text.replace("**", "").replace("`", "")
    return text.encode("latin-1", "replace").decode("latin-1")


def build_pdf(summary: str, charts: list) -> bytes:
    """Build the PDF report in memory and return its bytes.

    ``charts`` is a list of ``(png_bytes, title)``. Temporary image files are
    created per call and removed immediately, so concurrent users never collide.
    Requires the ``fpdf2`` package.
    """
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Business Intelligence Report")
    pdf.ln(12)
    pdf.set_font("Helvetica", "", 12)
    pdf.multi_cell(0, 8, pdf_safe(summary))

    for png_bytes, title in charts:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 10, pdf_safe(title))
        pdf.ln(12)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                tmp.write(png_bytes)
                tmp_path = tmp.name
            pdf.image(tmp_path, w=180)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    out = pdf.output()  # fpdf2 returns a bytearray (the legacy `fpdf` package does not)
    if not isinstance(out, (bytes, bytearray)) or not out:
        raise RuntimeError("PDF export needs the 'fpdf2' package (pip uninstall fpdf && pip install fpdf2).")
    return bytes(out)
