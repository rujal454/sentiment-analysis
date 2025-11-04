# ABSA Dashboard (Multi‑Dataset, RoBERTa)

A Streamlit dashboard for Aspect‑Based Sentiment Analysis (ABSA) that:
- Uploads and analyzes up to three CSV datasets in one UI
- Switches between datasets from the sidebar
- Supports Fast (rule‑based) and Accurate (RoBERTa) modes
- Provides filters: aspects, sentiments, minimum confidence, maximum reviews
- Shows Sentiment Analysis Overview, Average Confidence, Export & Summary
- Includes a built‑in Evaluation (accuracy/F1) demo without ground truth

## 1) Quickstart

```bash
# Clone your new repo (see Section 5 to create it first)
cd ABSA

# Create and activate a virtual env (Python 3.10+ recommended)
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Run the multi‑dataset dashboard (recommended)
streamlit run absa_multi_dashboard.py
```

Open the URL Streamlit prints (e.g., http://localhost:8504 or http://localhost:8501).

## 2) Using the Dashboard

- Top of page: upload CSVs for Dataset A, Dataset B, Dataset C.
- Sidebar:
  - Mode: Accurate (RoBERTa) or Fast (rule‑based)
  - CSV Parsing: choose delimiter/encoding, optionally skip bad lines
  - Select dataset: switch which dataset to visualize
  - Analysis Filters: aspects, sentiments, min confidence, maximum reviews
- Sections:
  - Sentiment Analysis Overview: donut, aspect bar, heatmap
  - Average Prediction Confidence by Aspect (if available)
  - ABSA Predictions table + CSV download
  - Export & Summary: summary table, top aspects, quick stats, downloads
  - Model Evaluation (no upload required): click Run Evaluation to see demo

Notes:
- Accurate mode downloads `cardiffnlp/twitter-roberta-base-sentiment-latest`. If offline, it falls back to Fast mode automatically.
- Very large CSVs: reduce “Max reviews per dataset” in sidebar.

## 3) File formats for uploads (optional)

- CSV must have a review text column (auto‑detected) and optionally a rating column (1–5) for better priors.
- If auto‑detection picks the wrong text column, set a clearer name like `review_text` or `reviewText`.
- Use CSV Parsing controls to fix delimiter/encoding issues.

## 4) Legacy single‑dataset dashboard

You can still run the original dashboard:
```bash
streamlit run absa_dashboard.py
```

## 5) Create a new GitHub repository and push

```bash
# From project root
rm -rf .git
git init
git add -A
git commit -m "feat: ABSA multi-dataset Streamlit dashboard"

git branch -M main
# Replace YOUR_USERNAME and REPO_NAME
git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git
# If using a PAT (recommended):
# git remote set-url origin https://<TOKEN>@github.com/YOUR_USERNAME/REPO_NAME.git

git push -u origin main
```

## 6) Troubleshooting

- Transformers model download is slow or blocked:
  - Use Fast mode, or ensure internet access, then retry Accurate mode.
- Streamlit warning: “replace use_container_width with width”
  - This repo sets `width='stretch'` in charts.
- Arrow conversion error (mixed dtypes): handled in UI; if you see it in custom changes, coerce columns to string before `st.dataframe`.
- KaggleHub (if you run `main.py`): set a writable cache
  ```bash
  export KAGGLEHUB_CACHE_DIR="$(pwd)/.kagglehub_cache"
  python main.py
  ```

## 7) Project structure

```
absa.py                     # ABSA models (RoBERTa + rule-based)
absa_multi_dashboard.py     # New multi-dataset Streamlit app (recommended)
absa_dashboard.py           # Legacy single-dataset dashboard
absa_evaluation.py          # Evaluation utilities + demo
requirements.txt            # Python dependencies
README.md                   # This guide
```

## 8) License

Add your preferred license here (MIT/Apache-2.0/etc.).


