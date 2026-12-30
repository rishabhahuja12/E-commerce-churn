# RetentionOS — E-Commerce Retention BI V1

An end-to-end customer segmentation, cohort retention, statistical validation, and churn-risk analytics platform built with PostgreSQL, Pandas, SciPy/statsmodels, XGBoost, SHAP, Altair, and Streamlit.

The built-in dataset is synthetic (seed `42`) and is **not** evidence about a real retailer.

## What Is Included

- **Synthetic Data Generator:** Reproducible behavioral archetypes with controlled data flaws (`src/database/generate_synthetic_data.py`; supports in-memory generation on cloud deploys).
- **Data Cleaning & Contracts:** Deterministic Excel-equivalent cleaning, mixed-date parsing, validation, and canonical segment exports (`src/pipeline/data_quality.py`).
- **PostgreSQL Layer:** Normalized schema, safe batch seeder, canonical RFM & cohort SQL queries, read-only transaction loader, and `customer_analytics` upsert write-back (`src/database/`).
- **RFM & Cohorts:** Canonical quintile scoring (all 7 segments populated) and monthly cohort retention (`src/pipeline/rfm_analysis.py`).
- **EDA & Hypothesis Testing:** Skewness, IQR outliers, correlation matrix, Welch t-test + Cohen's *d*, one-way ANOVA + η² + Tukey HSD, chi-square, and Wilson-score 95% churn CI (`src/pipeline/eda_analysis.py`, executed `notebooks/eda_exploration.ipynb` with charts).
- **Churn Modeling & Explainability:** Logistic Regression baseline vs. XGBoost primary model on 8 non-PII behavioral features, 5-fold OOF training threshold selection, 5-fold CV ROC-AUC, and live SHAP attributions (`src/pipeline/churn_predictor.py`).
- **Triangulation:** Customer-grain SQL ↔ Pandas RFM and cohort verification (`src/pipeline/validate_metrics.py`).
- **Interactive Web App (RetentionOS):** Welcome screen with **PostgreSQL Live** (when `DATABASE_URL` is configured), **Explore Demo**, and **Upload Your Data** (CSV/XLSX with template download). Features cross-page global filters, live churn simulator, dynamic SHAP chart, dynamic cohort summary, and live session Excel/CSV/JSON exports (`src/app/main.py`).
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

### 3. Launch the Streamlit App

```powershell
streamlit run src/app/main.py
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

## Model Limitation

The V1 canonical churn label is `frequency >= 2 AND recency >= 90`, while behavioral features include `Recency` and `Frequency`. Although decision thresholds are now selected strictly from 5-fold out-of-fold training predictions (no `y_test` leakage), the XGBoost `ROC-AUC = 1.0000` still reflects label overlap rather than forward-looking forecasting. A production model should separate an earlier observation window (features) from a future outcome window (churn outcome).
