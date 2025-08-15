# Task_05_Descriptive_Stats

A complete, reproducible scaffold to:
1) Ingest a **small public dataset** (Syracuse Women’s Lacrosse cumulative stats),
2) Compute descriptive + derived statistics,
3) Challenge a **large language model (LLM)** (Gemini) with natural-language questions,
4) Validate LLM answers against ground truth,
5) Produce coach-facing recommendations (e.g., *"How do we win two more games?"*),
6) Generate a few quick visualizations.

> **Do NOT commit raw data or secrets.** `.gitignore` excludes `data/` and `outputs/`.

## Quick Start

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt

# Set your Gemini API key (rotate it if you posted it anywhere public)
# Windows (PowerShell):
setx GEMINI_API_KEY "YOUR_NEW_KEY"
# macOS/Linux:
export GEMINI_API_KEY="YOUR_NEW_KEY"

# Run end-to-end using SU’s 2025 PDF
python scripts/run_all.py --source-url "https://s3.us-east-2.amazonaws.com/sidearm.nextgen.sites/suathletics.com/stats/wlacrosse/2025/pdf/cume.pdf"

# Or use your local PDF
python scripts/run_all.py --pdf "C:\Users\aksha\Downloads\data pdf format"

# Ask the LLM and produce coach report
python scripts/run_all.py --pdf "C:\Users\aksha\Downloads\data pdf format" --ask-llm
