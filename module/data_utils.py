"""Data loading, cleaning, and Gemini-response helpers for the BI Assistant."""

import difflib
import json
import logging
import os
import re

import chardet
import google.generativeai as genai
import pandas as pd

logger = logging.getLogger("bi_assistant.data_utils")

SUPPORTED_EXTENSIONS = (".csv", ".xlsx")
ROLE_NAMES = ("Revenue", "Product", "Region", "Month")


# --------------------------------------------------------------------------- #
# File loading
# --------------------------------------------------------------------------- #
def _read_csv(filepath):
    """Read a CSV, trying the detected encoding first, then safe fallbacks."""
    with open(filepath, "rb") as f:
        detected = chardet.detect(f.read(200_000)).get("encoding")

    last_error = None
    for encoding in (detected, "utf-8-sig", "latin-1"):  # latin-1 can decode any bytes
        if not encoding:
            continue
        try:
            return pd.read_csv(filepath, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise last_error


def _make_unique(columns):
    """Rename duplicate column names (a, a -> a, a_2) so plotting doesn't break."""
    seen, result = {}, []
    for col in columns:
        if col in seen:
            seen[col] += 1
            result.append(f"{col}_{seen[col]}")
        else:
            seen[col] = 1
            result.append(col)
    return result


def load_and_clean_data(filepath):
    """Load a .csv or .xlsx file and return a cleaned DataFrame."""
    ext = os.path.splitext(filepath)[-1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported file format. Please upload a .csv or .xlsx file.")

    try:
        if ext == ".csv":
            df = _read_csv(filepath)
        else:
            df = pd.read_excel(filepath, engine="openpyxl")
    except Exception as exc:
        raise ValueError(f"File read error: {exc}") from exc

    df = df.dropna(how="all").dropna(axis=1, how="all")  # drop fully empty rows/columns
    if df.empty:
        raise ValueError("The file contains no data.")

    # astype(str) avoids a crash when Excel headers are numbers.
    df.columns = _make_unique(df.columns.astype(str).str.strip())
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Column matching
# --------------------------------------------------------------------------- #
def _match_column(name, column_list):
    """Return the best matching column (exact, case-insensitive, then fuzzy) or None."""
    if not name:
        return None
    columns = list(column_list)
    name = str(name).strip()
    if name in columns:
        return name
    lowered = {str(c).lower(): c for c in columns}
    if name.lower() in lowered:
        return lowered[name.lower()]
    matches = difflib.get_close_matches(name, [str(c) for c in columns], n=1, cutoff=0.6)
    return matches[0] if matches else None


def normalize_column_name(name, column_list):
    """Map a (possibly misspelled) column name onto a real one; unchanged if nothing fits."""
    if not name:
        return None
    return _match_column(name, column_list) or name


# --------------------------------------------------------------------------- #
# Gemini helpers
# --------------------------------------------------------------------------- #
def _extract_json(text):
    """Parse JSON from a model reply, tolerating ```json fences and surrounding prose."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Fall back to the outermost {...} or [...] block in the text.
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = cleaned.find(opener), cleaned.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("Response did not contain valid JSON.")


def infer_column_roles(df, api_key):
    """Ask Gemini which columns play the Revenue / Product / Region / Month roles.

    Raises on failure (rather than returning {}) so callers can show a warning
    and so failed results are never cached.
    """
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-3.8-flash"))

    table_sample = df.head(10).to_csv(index=False)  # CSV avoids the extra 'tabulate' dependency
    prompt = f"""
You are a multilingual data analyst.

From the table below, infer which column best represents each role:
- Revenue (numeric sales amount)
- Product (product names or types)
- Region (geographic area)
- Month (date or month field)

Use the exact column names from the table. If no column fits a role, use null.

Respond ONLY in this JSON format:
{{
  "Revenue": "...",
  "Product": "...",
  "Region": "...",
  "Month": "..."
}}

Table (CSV):
{table_sample}
"""
    response = model.generate_content(prompt, request_options={"timeout": 60})
    roles = _extract_json(response.text)
    if not isinstance(roles, dict):
        raise ValueError("Column roles response was not a JSON object.")

    # Keep only columns that really exist in the data.
    return {role: _match_column(roles.get(role), df.columns) for role in ROLE_NAMES}


def clean_gemini_json(response_text):
    """Parse Gemini's analysis reply into a dict.

    Raises ValueError if it can't be parsed, so the app can show a real error
    instead of presenting a placeholder as if it were an analysis.
    """
    try:
        return _extract_json(response_text)
    except ValueError:
        logger.warning("Failed to parse Gemini response")
        raise
