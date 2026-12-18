# 🧠 Business Intelligence Workflow Assistant

A Streamlit web app that turns a CSV or Excel file into a business analysis. Upload your data, ask a question in plain language, and get an AI-written summary, charts, and a downloadable PDF report.

## Features

- Upload CSV or Excel (`.csv`, `.xlsx`) files
- Automatic detection of key columns (Revenue, Product, Region, Month) from column names, with Gemini as a backup for unusual names
- Executive summary written by Google's Gemini, in English, Filipino, Spanish, Japanese or Chinese
- Standard revenue charts (by product, by month, by region) plus charts suggested by the AI for your question
- One-click PDF report
- Built for several people using it at once: uploads and results are kept per visitor, and nothing is shared between sessions

## Project structure

```
app/app.py               Streamlit interface
module/data_utils.py     File loading and cleaning, column-role detection, JSON parsing
module/insight_engine.py Gemini prompts and responses
module/charts.py         Chart drawing
module/reporting.py      PDF export and report helpers
notebooks/               Exploration notebooks (cleaning, insights, visualization, reporting)
data/                    Sample datasets
reports/                 Example generated reports
```

## Run locally

You need Python 3.10 or newer and a [Google Gemini API key](https://aistudio.google.com/apikey).

```bash
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate

pip install -r requirements.txt
```

Create a file named `.env` in the project root (it is git-ignored, never commit it):

```
GOOGLE_API_KEY=your-key-here
```

Then start the app:

```bash
streamlit run app/app.py
```

Open http://localhost:8501 and try `data/sample_sales.csv`.

## Configuration

Set these as environment variables, in `.env`, or in your hosting provider's settings.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GOOGLE_API_KEY` | yes | none | Gemini API key |
| `GEMINI_MODEL` | no | `gemini-3.5-flash-lite` | Gemini model name |
| `GEMINI_TIMEOUT` | no | `120` | Seconds to wait for Gemini before giving up |
| `MAX_UPLOAD_MB` | no | `20` | Largest file accepted |
| `MAX_AI_CALLS_PER_SESSION` | no | `25` | AI requests allowed per visitor session |

## Deploy on Railway

1. Create a new Railway project and choose **Deploy from GitHub repo**.
2. In the service's **Variables** tab, add `GOOGLE_API_KEY`.
3. In **Settings → Deploy**, set the **Custom Start Command** to:
   ```
   streamlit run app/app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true
   ```
4. In **Settings → Networking**, generate a public domain.

Never put your API key in the code or the repository. Also consider setting a spending cap or quota on the key in Google Cloud, since anyone with the link can trigger AI requests.

## Privacy

To produce the analysis, the first 10 rows of the uploaded file are sent to Google's Gemini API. Don't upload data you aren't allowed to share.

## Known limitations

- PDF export supports Latin characters only. Japanese and Chinese text in the PDF appears as `?`.
- The per-session AI request limit is a simple safeguard, not strict rate limiting.