"""Business Intelligence Workflow Assistant (Streamlit app).

Upload a CSV/Excel file, ask a business question in natural language, and get
an AI-written summary, charts, and a downloadable PDF report.

Configuration (environment variables, a .env file, or Streamlit secrets):
    GOOGLE_API_KEY             required  - Gemini API key
    GEMINI_MODEL               optional  - default "gemini-2.0-flash"
    MAX_UPLOAD_MB              optional  - default 20
    MAX_AI_CALLS_PER_SESSION   optional  - default 25
"""

import hashlib
import json
import logging
import os
import random
import re
import sys
import tempfile
from io import BytesIO

import google.generativeai as genai
import pandas as pd
import seaborn as sns
import streamlit as st
from dotenv import load_dotenv
from fpdf import FPDF
from matplotlib.figure import Figure

# Make the sibling `module` package importable regardless of where the app is launched from.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from module.data_utils import (  # noqa: E402
    clean_gemini_json,
    infer_column_roles,
    load_and_clean_data,
    normalize_column_name,
)

# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #
load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("bi_assistant")

# Must be the first Streamlit call.
st.set_page_config(page_title="🌐 BI Assistant", layout="wide")

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
MAX_CALLS_PER_SESSION = int(os.getenv("MAX_AI_CALLS_PER_SESSION", "25"))
MAX_CHARTS = 6

sns.set_theme(style="whitegrid")

LANGUAGES = {
    "English": {
        "instruction": "Respond in English.",
        "default_prompt": "Analyze the following dataset and provide a business-oriented summary with trends, patterns, and recommendations.",
    },
    "Filipino": {
        "instruction": "Isulat ang sagot sa Filipino.",
        "default_prompt": "Suriin ang dataset at magbigay ng buod na nakatuon sa negosyo, kasama ang mga uso, pattern, at mga rekomendasyon.",
    },
    "Spanish": {
        "instruction": "Responde en Español.",
        "default_prompt": "Analiza el siguiente conjunto de datos y proporciona un resumen orientado al negocio con tendencias, patrones y recomendaciones.",
    },
    "Japanese": {
        "instruction": "日本語で回答してください。",
        "default_prompt": "次のデータセットを分析し、傾向、パターン、および提言を含むビジネスに焦点を当てた要約を提供してください。",
    },
    "Chinese": {
        "instruction": "请用中文回答。",
        "default_prompt": "分析以下数据集，并提供包含趋势、模式和建议的业务导向摘要。",
    },
}


def get_api_key():
    """Read the Gemini key from the environment first, then Streamlit secrets."""
    key = os.getenv("GOOGLE_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GOOGLE_API_KEY")
    except Exception:  # no secrets file configured
        return None


API_KEY = get_api_key()
if not API_KEY:
    st.error("⚠️ This app is not configured yet: the GOOGLE_API_KEY setting is missing.")
    st.stop()
genai.configure(api_key=API_KEY)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def ask_gemini(prompt: str) -> str:
    """Call Gemini with a per-session cap so one visitor can't burn the whole quota."""
    used = st.session_state.get("ai_calls", 0)
    if used >= MAX_CALLS_PER_SESSION:
        raise RuntimeError("AI request limit reached for this session. Please try again later.")
    st.session_state["ai_calls"] = used + 1
    model = genai.GenerativeModel(MODEL_NAME)
    response = model.generate_content(prompt, request_options={"timeout": 90})
    return response.text.strip()


@st.cache_data(show_spinner="Reading file...", max_entries=10, ttl=3600)
def load_dataframe(file_bytes: bytes, suffix: str) -> pd.DataFrame:
    """Parse an upload using a private temp file that is always cleaned up."""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        return load_and_clean_data(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@st.cache_data(show_spinner="Inferring column roles...", max_entries=10, ttl=3600)
def get_column_roles(df: pd.DataFrame, _api_key: str) -> dict:
    return infer_column_roles(df, _api_key)


def generate_random_prompt(language: str) -> str:
    """Ask Gemini for a handful of business questions and pick one at random."""
    cfg = LANGUAGES[language]
    prompt = f"""
You are an intelligent multilingual business analyst.

{cfg['instruction']}

Given the instruction:
"{cfg['default_prompt']}"

Generate 5 diverse and useful business prompts related to a dataset (e.g. sales, finance, marketing, churn).

Respond ONLY in raw JSON list format like:
[
"Prompt 1",
"Prompt 2",
"Prompt 3"
]
"""
    raw = ask_gemini(prompt)
    cleaned = raw.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned.strip())
    prompts = json.loads(cleaned)
    if not (isinstance(prompts, list) and prompts and all(isinstance(p, str) for p in prompts)):
        raise ValueError("Gemini did not return a list of prompts.")
    return random.choice(prompts)


def build_analysis_prompt(df: pd.DataFrame, roles: dict, user_prompt: str, instruction: str) -> str:
    sample = json.loads(df.head(10).to_json(orient="records", date_format="iso", force_ascii=False))
    return f"""
{instruction}

You are a multilingual business analyst.

Using the sample data and column role hints below, analyze the uploaded dataset and respond in JSON format.
Use ONLY column names that exist in the data: {json.dumps(list(df.columns), ensure_ascii=False)}

**User Prompt**: {user_prompt.strip()}

Respond ONLY in this JSON format ("hue" is optional):
{{
  "summary": "...",
  "charts": [
    {{
      "chart_type": "bar" | "line" | "pie",
      "x": "...",
      "y": "...",
      "hue": "...",
      "title": "..."
    }}
  ]
}}

Column Role Hints: {json.dumps(roles, ensure_ascii=False)}
Sample Data: {json.dumps(sample, indent=2, ensure_ascii=False)}
"""


def render_chart(df: pd.DataFrame, spec: dict, index: int):
    """Draw one chart in memory and return (png_bytes, title).

    Uses matplotlib's Figure directly (not pyplot) so concurrent users can't
    interfere with each other's figures.
    """
    chart_type = str(spec.get("chart_type", "")).lower()
    title = spec.get("title") or f"Chart {index + 1}"
    x = normalize_column_name(spec.get("x"), df.columns)
    y = normalize_column_name(spec.get("y"), df.columns)
    hue = normalize_column_name(spec["hue"], df.columns) if spec.get("hue") else None

    fig = Figure(figsize=(10, 6))
    ax = fig.subplots()

    if chart_type == "bar":
        sns.barplot(data=df, x=x, y=y, hue=hue, estimator="sum", errorbar=None, ax=ax)
    elif chart_type == "line":
        sns.lineplot(data=df, x=x, y=y, hue=hue, estimator="sum", errorbar=None, ax=ax)
    elif chart_type == "pie":
        pie_data = df.groupby(x)[y].sum()
        ax.pie(pie_data, labels=pie_data.index, autopct="%1.1f%%")
    else:
        raise ValueError(f"Unsupported chart type: {chart_type!r}")

    ax.set_title(title)
    if chart_type != "pie":
        ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    return buf.getvalue(), title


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
    """Build the PDF report fully in memory (temp image files are removed immediately)."""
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


def run_analysis(df: pd.DataFrame, roles: dict, user_prompt: str, instruction: str):
    """Run the Gemini analysis and render charts + PDF. Returns a result dict or None."""
    raw = ""
    with st.spinner("🔍 Analyzing with Gemini..."):
        try:
            raw = ask_gemini(build_analysis_prompt(df, roles, user_prompt, instruction))
            parsed = clean_gemini_json(raw)
            summary = parsed["summary"]
            chart_specs = parsed.get("charts", [])
            if not isinstance(summary, str) or not isinstance(chart_specs, list):
                raise ValueError("Unexpected response structure.")
        except Exception as exc:
            logger.exception("Analysis failed")
            st.error(f"❌ Could not get a valid analysis from Gemini. {exc if isinstance(exc, RuntimeError) else 'Please try again or rephrase your question.'}")
            if raw:
                with st.expander("Raw response"):
                    st.code(raw)
            return None

        charts, chart_errors = [], []
        for i, spec in enumerate(chart_specs[:MAX_CHARTS]):
            try:
                charts.append(render_chart(df, spec, i))
            except Exception as exc:
                logger.warning("Chart %d failed: %s", i + 1, exc)
                chart_errors.append(f"Chart {i + 1} could not be drawn: {exc}")

        try:
            pdf_bytes = build_pdf(summary, charts)
        except Exception:
            logger.exception("PDF build failed")
            pdf_bytes = None

    return {"summary": summary, "charts": charts, "chart_errors": chart_errors, "pdf": pdf_bytes}


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
st.title("🌐 Business Intelligence Assistant")

language = st.sidebar.selectbox("🌍 Output Language", list(LANGUAGES))
lang_cfg = LANGUAGES[language]
st.sidebar.caption(
    "🔒 A small sample of your data (the first 10 rows) is sent to Google's Gemini API "
    "to produce the analysis. Don't upload confidential data you can't share."
)
if language in ("Japanese", "Chinese"):
    st.sidebar.info("PDF export currently supports Latin characters only; Japanese/Chinese text will appear as '?'.")

uploaded_file = st.file_uploader("📤 Upload CSV or Excel file", type=["csv", "xlsx"])
if not uploaded_file:
    st.info("Upload a CSV or Excel file to get started.")
    st.stop()

if uploaded_file.size > MAX_UPLOAD_MB * 1024 * 1024:
    st.error(f"❌ File is too large (limit: {MAX_UPLOAD_MB} MB).")
    st.stop()

file_bytes = uploaded_file.getvalue()
file_key = hashlib.sha256(file_bytes).hexdigest()
if st.session_state.get("file_key") != file_key:  # new file -> drop old results
    st.session_state["file_key"] = file_key
    st.session_state.pop("result", None)

try:
    df = load_dataframe(file_bytes, os.path.splitext(uploaded_file.name)[-1].lower())
except Exception as exc:
    logger.exception("Failed to read upload")
    st.error(f"❌ Couldn't read that file. Please check it's a valid CSV/Excel file. ({exc})")
    st.stop()

if df.empty:
    st.error("❌ The file has no data rows.")
    st.stop()

st.subheader("📋 Preview Data")
st.dataframe(df.head(15))

try:
    inferred_roles = get_column_roles(df, API_KEY)
    with st.expander("🔍 Inferred column roles"):
        st.json(inferred_roles)
except Exception:
    logger.exception("Role inference failed")
    st.warning("⚠️ Column role inference failed; continuing without it.")
    inferred_roles = {}

# Reset the question box to the default when the language changes.
if st.session_state.get("prompt_lang") != language:
    st.session_state["user_prompt"] = lang_cfg["default_prompt"]
    st.session_state["prompt_lang"] = language

if st.button("🎲 Generate a sample question"):
    try:
        with st.spinner("Generating..."):
            st.session_state["user_prompt"] = generate_random_prompt(language)
        st.success("✅ Sample question generated.")
    except Exception as exc:
        logger.exception("Random prompt generation failed")
        st.error(f"❌ Could not generate a question. {exc if isinstance(exc, RuntimeError) else 'Please try again.'}")

user_prompt = st.text_area("📝 Enter your business question:", height=100, key="user_prompt")

if st.button("🔍 Analyze", type="primary", disabled=not user_prompt.strip()):
    result = run_analysis(df, inferred_roles, user_prompt, lang_cfg["instruction"])
    if result:
        st.session_state["result"] = result

# Results are kept in session state so reruns (e.g. clicking download) don't re-call Gemini.
result = st.session_state.get("result")
if result:
    st.subheader("🧠 Executive Summary")
    st.markdown(result["summary"])

    st.subheader("📊 Visualizations")
    for png_bytes, _title in result["charts"]:
        st.image(png_bytes)
    for message in result["chart_errors"]:
        st.warning(f"⚠️ {message}")
    if not result["charts"] and not result["chart_errors"]:
        st.caption("No charts were suggested for this question.")

    st.subheader("📄 Export Report to PDF")
    if result["pdf"]:
        st.download_button(
            "📥 Download Report as PDF",
            data=result["pdf"],
            file_name="bi_report.pdf",
            mime="application/pdf",
        )
    else:
        st.warning("⚠️ The PDF could not be generated for this report.")
