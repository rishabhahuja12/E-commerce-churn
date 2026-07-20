# E-Commerce Retention BI Dashboard

An end-to-end analytics project for customer segmentation, retention analysis, and churn-risk prioritization.

## Included in this repository

- Synthetic transaction generation and data-quality validation
- PostgreSQL schema, seed loader, and SQL analytics
- Pandas RFM and cohort analysis
- EDA and statistical tests
- Logistic Regression baseline and XGBoost churn model
- SHAP explanation support
- Streamlit dashboard
- Automated tests
- Power BI dashboard asset

The data is synthetic and is generated locally. It is not evidence about a real retailer.

## Repository structure

~~~text
.
├── README.md
├── .env.example
├── .gitignore
├── requirements.txt
├── pytest.ini
├── src/
│   ├── app/main.py
│   ├── database/
│   │   ├── generate_synthetic_data.py
│   │   ├── queries.sql
│   │   ├── schema.sql
│   │   └── seed.py
│   └── pipeline/
│       ├── churn_predictor.py
│       ├── data_quality.py
│       ├── eda_analysis.py
│       ├── rfm_analysis.py
│       └── validate_metrics.py
├── tests/
│   └── test_pipeline.py
└── powerbi/
    └── ecom_retention_dashboard.pbix
~~~

Local data, private project notes, working instructions, and internal documentation are intentionally excluded from the public repository.

## Setup

~~~powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
~~~

Copy .env.example to .env when using PostgreSQL.

## Run the pipeline

~~~powershell
python src/database/generate_synthetic_data.py
python -c "from src.pipeline.data_quality import clean_to_excel; clean_to_excel('data/raw_transactions.csv', 'data/cleaned_transactions.xlsx')"
python -m src.pipeline.eda_analysis
python -m src.pipeline.validate_metrics
python -m src.database.seed
streamlit run src/app/main.py
~~~

The Streamlit app can use the cleaned local workbook when PostgreSQL is unavailable.

## Verify

~~~powershell
python -m compileall src tests
pytest -q
~~~

Before publishing any result, validate the metric definition, reconcile independent calculations, and document statistical/model limitations.

## Model limitation

The V1 churn label uses frequency >= 2 AND recency >= 90, while the demonstration features include Recency and Frequency. The resulting model metrics are therefore a pipeline demonstration, not production forecasting evidence. A production model should use an earlier observation window and a future outcome window.


For the complete local V1 run after the cleaned workbook exists:

~~~powershell
python -m src.pipeline.run_pipeline
~~~

Add `--writeback` only when DATABASE_URL points to the intended PostgreSQL database.
