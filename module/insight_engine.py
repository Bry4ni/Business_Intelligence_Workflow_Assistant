"""Gemini-powered insight generation for the BI Assistant.

This module has no Streamlit dependency, so it can be used from the web app and
from notebooks alike. ``genai.configure(api_key=...)`` must be called first
(``app.py`` does this at start-up).
"""

import json
import logging
import os
import random
import re
import time

import google.generativeai as genai
import pandas as pd
from google.api_core import exceptions as google_exceptions

from module.data_utils import clean_gemini_json

logger = logging.getLogger("bi_assistant.insight_engine")

DEFAULT_MODEL = "gemini-3.5-flash-lite"


class InsightError(Exception):
    """Gemini answered, but not in a usable format. ``raw`` holds the reply for debugging."""

    def __init__(self, message, raw=""):
        super().__init__(message)
        self.raw = raw


_TRANSIENT_ERRORS = (google_exceptions.ServiceUnavailable, google_exceptions.InternalServerError)


def ask_gemini(prompt: str, timeout=None) -> str:
    """Send one prompt to Gemini and return the reply text.

    The time limit comes from ``GEMINI_TIMEOUT`` (default 120 seconds). Temporary
    server errors are retried once; a timeout is not retried.
    """
    timeout = timeout or int(os.getenv("GEMINI_TIMEOUT", "120"))
    model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
    for attempt in (1, 2):
        try:
            response = model.generate_content(prompt, request_options={"timeout": timeout})
            return response.text.strip()
        except _TRANSIENT_ERRORS:
            if attempt == 2:
                raise
            logger.warning("Gemini temporarily unavailable; retrying once")
            time.sleep(2)
        except ValueError as exc:  # reply had no text (e.g. blocked or empty)
            raise InsightError("Gemini returned an empty response. Please try again.") from exc


def generate_insight_from_df(df: pd.DataFrame, prompt_template: str) -> str:
    """Backwards-compatible helper: run a prompt and return Gemini's answer.

    If the template contains the placeholder ``{data}``, it is replaced with a CSV
    preview of the first 20 rows; otherwise the template is sent unchanged.
    """
    prompt = prompt_template
    if "{data}" in prompt_template:
        prompt = prompt_template.replace("{data}", df.head(20).to_csv(index=False))
    return ask_gemini(prompt)


def generate_sample_question(instruction: str, default_prompt: str, ask=ask_gemini) -> str:
    """Ask Gemini for a few business questions and return one at random.

    ``ask`` can be swapped for a wrapper (e.g. one that enforces usage limits).
    """
    prompt = f"""
You are an intelligent multilingual business analyst.

{instruction}

Given the instruction:
"{default_prompt}"

Generate 5 diverse and useful business prompts related to a dataset (e.g. sales, finance, marketing, churn).

Respond ONLY in raw JSON list format like:
[
"Prompt 1",
"Prompt 2",
"Prompt 3"
]
"""
    raw = ask(prompt)
    cleaned = raw.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned.strip())
    try:
        prompts = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise InsightError("Gemini did not return a valid list of questions.", raw=raw) from exc
    if not (isinstance(prompts, list) and prompts and all(isinstance(p, str) for p in prompts)):
        raise InsightError("Gemini did not return a valid list of questions.", raw=raw)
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


def analyze_dataframe(df: pd.DataFrame, roles: dict, user_prompt: str, instruction: str, ask=ask_gemini):
    """Analyze the data for a business question. Returns ``(summary, chart_specs)``.

    Errors from the API call itself propagate unchanged; a reply that can't be
    understood raises ``InsightError`` (with the raw text attached).
    """
    raw = ask(build_analysis_prompt(df, roles, user_prompt, instruction))
    try:
        parsed = clean_gemini_json(raw)
        summary = parsed["summary"]
        chart_specs = parsed.get("charts", [])
        if not isinstance(summary, str) or not isinstance(chart_specs, list):
            raise ValueError("Unexpected response structure.")
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise InsightError("Gemini's reply was not in the expected format.", raw=raw) from exc
    return summary, chart_specs