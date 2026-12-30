# RetentionOS — E-Commerce Retention BI V1

An end-to-end customer segmentation, cohort retention, statistical validation, and churn-risk analytics platform built with PostgreSQL, Pandas, SciPy/statsmodels, XGBoost, SHAP, Altair, and Streamlit.

The built-in dataset is synthetic (seed `42`) and is **not** evidence about a real retailer.

## What Is Included

- **Synthetic Data Generator:** Reproducible behavioral archetypes with controlled data flaws (`src/database/generate_synthetic_data.py`; supports in-memory generation on cloud deploys).
- **Data Cleaning & Contracts:** Deterministic Excel-equivalent cleaning, mixed-date parsing, validation, and canonical segment exports (`src/pipeline/data_quality.py`).
- **PostgreSQL Layer:** Normalized schema, safe batch seeder, canonical RFM & cohort SQL queries, read-only transaction loader, and `customer_analytics` upsert write-back (`src/database/`).
- **RFM & Cohorts:** Canonical quintile scoring (all 7 segments populated) and monthly cohort retention (`src/pipeline/rfm_analysis.py`).
- **EDA & Hypothesis Testing:** Skewness, IQR outliers, correlation matrix, Welch t-test + Cohen's *d*, one-way ANOVA + η² + Tukey HSD, chi-square, and Wilson-score 95% churn CI (`src/pipeline/eda_analysis.py`, executed `notebooks/eda_exploration.ipynb` with charts).
- **Churn Modeling & Explainability (V1.1 Temporal Split):** Leak-free observation window (`<= snapshot - 90d`) → future 90-day outcome window on 11 non-PII behavioral features (`src/pipeline/churn_predictor.py`). Benchmarks Logistic Regression (`0.8641` test ROC-AUC) vs. XGBoost (`0.9621` test ROC-AUC) with 5-fold OOF training threshold selection (`0.4404`) and live SHAP attributions.
- **Triangulation:** Customer-grain SQL ↔ Pandas RFM and cohort verification (`src/pipeline/validate_metrics.py`).
- **Interactive Web App (RetentionOS):** Editorial financial-ledger UI (`Instrument Serif` + `Plus Jakarta Sans` + `JetBrains Mono`, warm bone `#FAF9F6` canvas, hairline borders, monosemantic accents) with **PostgreSQL Live** (when `DATABASE_URL` is configured), **Explore Demo**, and **Upload Ledger** (CSV/XLSX with template download). Features cross-page filters, temporal window timeline, interactive 11-feature simulator, live SHAP chart, *Economist*-style cohort matrix, and live session Excel/CSV/JSON exports (`src/app/main.py`).
- **Automated Tests:** Contract, statistical, ML leakage/threshold, dependency, and SQL alignment checks (`tests/`).
- **Power BI Placeholder:** `powerbi/ecom_retention_dashboard.pbix` is an empty placeholder reserved for manual Power BI Desktop authoring (see manual dashboard spec in local docs).

## Repository Structure

```text
.
├── .env.example
├── .gitignore
├── .streamlit/config.toml
├── README.md
├── pytest.ini
├── requirements.txt
├── runtime.txt
├── notebooks/
│   └── eda_exploration.ipynb
├── powerbi/
│   └── ecom_retention_dashboard.pbix
├── src/
│   ├── app/
│   │   └── main.py
│   ├── database/
│   │   ├── analytics.py
│   │   ├── generate_synthetic_data.py
│   │   ├── queries.sql
│   │   ├── schema.sql
│   │   └── seed.py
│   └── pipeline/
│       ├── churn_predictor.py
│       ├── data_quality.py
│       ├── eda_analysis.py
│       ├── rfm_analysis.py
│       ├── run_pipeline.py
│       └── validate_metrics.py
└── tests/
    ├── test_database_contracts.py
    └── test_pipeline.py
```

Generated data, `.env`, private working notes, and internal docs are intentionally excluded from the public repository.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

To run the test suite locally, also install `pytest`:

```powershell
python -m pip install pytest
```

Copy `.env.example` to `.env` when connecting to PostgreSQL (`DATABASE_URL` or `DB_HOST`/`DB_PORT`/`DB_NAME`/`DB_USER`/`DB_PASSWORD`).

## Quick Start (Local)

### 1. Generate & Clean Data (Optional for the UI)

The Streamlit app auto-generates the seed-42 demo dataset in memory if `data/` files are absent. To generate the local Excel source of truth for the CLI pipeline and PostgreSQL:

```powershell
python src/database/generate_synthetic_data.py
python -c "from src.pipeline.data_quality import clean_to_excel; clean_to_excel('data/raw_transactions.csv', 'data/cleaned_transactions.xlsx')"
```

### 2. Run the Full V1 Pipeline

```powershell
python -m src.pipeline.run_pipeline
python -m src.pipeline.validate_metrics
```

With PostgreSQL configured:

```powershell
psql "$env:DATABASE_URL" -v ON_ERROR_STOP=1 -f src/database/schema.sql
python -m src.database.seed
python -m src.pipeline.run_pipeline --writeback
python -m src.pipeline.validate_metrics --postgres
```

### 3. Launch the Flagship React + FastAPI App (Recommended)

```powershell
cd frontend && npm install && npm run build && cd ..
.venv\Scripts\python.exe -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` (API docs at `http://127.0.0.1:8000/docs`). For frontend hot-reload during development, run `npm run dev` inside `frontend/` (`http://127.0.0.1:5173`, proxying `/api` to `:8000`).

### 4. Alternative: Launch the Streamlit App

```powershell
.venv\Scripts\python.exe -m streamlit run src/app/main.py
```

## Verify

```powershell
python -m compileall src tests
pytest -q
```

## Deployment (Streamlit Community Cloud)

1. Push `main` to GitHub.
2. In Streamlit Community Cloud, connect the repository and set the entrypoint to `src/app/main.py`.
3. *(Optional)* Add `DATABASE_URL` under **Settings → Secrets** to enable **Connect PostgreSQL** (for example, a Neon serverless PostgreSQL instance seeded with the cleaned workbook). Without `DATABASE_URL`, **Explore Demo** runs automatically via the seed-42 in-memory generator and users can upload their own CSV/XLSX files.

## Required Upload Schema

Uploaded CSV/Excel files must include these 6 columns (a downloadable template is built into the Upload screen):

`transaction_id, customer_id, transaction_date, order_amount, item_count, category`

Customer PII (`name`, `email`, `address`) is never used as ML features or surfaced in UI tables/exports.

## Operations & Reliability (V1)

- **Structured JSON logging:** `src/pipeline/logging_config.py` emits single-line JSON logs with `duration_ms` for pipeline stages, database queries, and Streamlit loads.
- **Database timeouts & secrets:** `get_db_connection()` reads `DATABASE_URL` (or `DB_*`) from environment variables or Streamlit Cloud `st.secrets` only, with `connect_timeout=5s` and `statement_timeout=15000ms`. All SQL queries are parameterized; `customer_analytics` writes are idempotent (`ON CONFLICT DO UPDATE`).
- **Backups:** When hosting on Neon PostgreSQL, enable automated point-in-time backups; for self-hosted PostgreSQL, run `pg_dump "$env:DATABASE_URL" -Fc -f backup.dump`.
- **Upload safety:** CSV/Excel uploads are capped at `25 MB` / `250,000` rows with a short per-session cooldown, and the Customer Directory uses batched search + pagination.

## Model Methodology & Limitations

- **Descriptive Snapshot KPI (SQL/BI):** `90d Inactivity Rate` uses `frequency >= 2 AND recency >= 90` to stay aligned across Excel, SQL, and Pandas triangulation.
- **Predictive ML Target (V1.1 Temporal Split):** Features are computed strictly from orders `<= cutoff_date` (`snapshot_date - 90 days`) for repeat buyers (`Frequency >= 2`), and the label is whether the customer made 0 orders in the subsequent 90-day outcome window `(cutoff_date, snapshot_date]`. Thresholds are selected strictly from 5-fold out-of-fold training predictions (no `y_test` leakage).
- **Limitations:** Single-order buyers (`Frequency == 1`) lie outside the repeat-buyer training cohort and are flagged `ModelEligible = False`. Because the dataset is synthetic (seed 42), performance reflects archetype structure and is not live retailer evidence. Short uploaded datasets without both temporal classes gracefully fall back to the snapshot rule with an explicit UI warning.
