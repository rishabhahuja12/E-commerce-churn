An end-to-end analytics and data science pipeline that integrates Excel data wrangling, SQL cohort analysis, Python machine learning for churn forecasting, and interactive Power BI business intelligence dashboards.

### Why This Project Exists (Learning Mission)
This is a **personal upskilling project**, built to become internship-ready as a data analyst. The explicit rule: **no tool is skipped in favor of a shortcut, and no claim is made without being checked.**
* Excel is used for real wrangling (Power Query, Pivot Tables, formulas) — not just opened and closed.
* SQL is used for real cohort and segmentation logic — not copy-pasted.
* Statistics is used to actually test claims (t-test, ANOVA, chi-square, confidence intervals) before they're reported as findings — not just charted and eyeballed.
* Python/Pandas/XGBoost is used to go beyond what Excel/SQL alone can do — and every model result is benchmarked against a Logistic Regression baseline, with class imbalance and decision-threshold choices made deliberately, not defaulted.
* Power BI is used to practice real BI fundamentals (star-schema data modeling, DAX measures with `CALCULATE`/`DIVIDE`) — not just chart-dragging.

Each tool is used **independently first**, then triangulated against the others (see [docs/09-metrics-catalog.md](#12-docs09-metrics-catalogmd) and the Validation Checklists in docs 06 and 07) so the same number is verified three different ways. This triangulation habit is also the seed of the automated Verification Layer planned for V2.

### The Business Story: The "So What"
**The Scenario:** In Q3, Online Retailer X noticed an alarming trend: customer churn led to an estimated **18% loss in potential revenue**. Marketing teams were blasting flat 10% coupon codes to all users, resulting in low conversion and margin dilution.

**The Solution:** This project aggregates raw transactions to identify customer value segments. By segmenting customers using SQL and training a predictive model, we:
* Flagged **142 high-risk, high-value customers** who were about to churn.
* Quantified **$32,000 in active revenue at risk**.
* Provided marketing with a targeted action list (e.g. prioritize win-back campaigns exclusively for the *At Risk* and *Can't Lose Them* segments).

### Technology Stack
* **Data Generation:** Python (Faker, NumPy) — synthetic but behaviorally realistic transaction data.
* **Data Cleaning & Wrangling:** Microsoft Excel (Pivot Tables, Power Query, formulas, conditional formatting).
* **Database & Modeling:** PostgreSQL (Neon serverless or local).
* **Data Science (ML):** Python 3.9+ (Pandas, Scikit-Learn for baseline + XGBoost, SHAP, SciPy/statsmodels for hypothesis testing and EDA).
* **Business Intelligence:** Microsoft Power BI (Desktop & Service).
* **Interactive UI:** Streamlit.

> **Why Postgres, not MySQL?** This is a deliberate choice, even in V1. A separate microservices backend project (built earlier) uses MySQL, but it is **not** what V1/V2 evolve from architecturally — V2's analytics platform is a new build on Postgres, so V1 is Postgres-native from day one to avoid a database migration later. See [doc 14](#17-docs14-v1-to-v2-bridgemd) for the full V1→V2 relationship.

### What Is Deliberately Out of Scope in V1
To keep this version genuinely learnable in a fixed timeframe, the following are **not** built here, even though they appear in the long-term vision:
* No Kafka / event-driven processing.
* No microservices split — this is a single, linear analytics pipeline.
* No LLM, RAG, agent, or chat interface.
* No Neo4j, Redis, or Langfuse.

These all arrive in V2. Scope discipline here is intentional — see [doc 14](#17-docs14-v1-to-v2-bridgemd).

### Directory Structure
```text
E-Commerce Customer Segment & Churn Risk Dashboard (V1)/
├── README.md
├── CLAUDE.md
├── AGENTS.md
├── requirements.txt
├── .gitignore
│
├── docs/
│   ├── 01-business-problem.md
│   ├── 02-data-generation.md
│   ├── 03-excel-wrangling.md
│   ├── 04-data-model.md
│   ├── 05-sql-cohort-analysis.md
│   ├── 06-rfm-segmentation.md
│   ├── 07-churn-model.md
│   ├── 08-statistics-and-eda.md
│   ├── 09-metrics-catalog.md
│   ├── 10-dashboard-spec.md
│   ├── 11-report-repository.md
│   ├── 12-deployment.md
│   ├── 13-project-roadmap.md
│   ├── 14-v1-to-v2-bridge.md
│   └── reports/
│       └── (dated insight reports go here — see doc 11)
│
├── notebooks/
│   └── eda_exploration.ipynb
│
├── src/
│   ├── database/
│   │   ├── schema.sql
│   │   ├── generate_synthetic_data.py
│   │   ├── seed.py
│   │   └── queries.sql
│   ├── pipeline/
│   │   ├── rfm_analysis.py
│   │   ├── churn_predictor.py
│   │   └── validate_metrics.py
│   └── app/
│       └── main.py
│
├── powerbi/
│   └── ecom_retention_dashboard.pbix
│
└── data/
    ├── raw_transactions.csv          (generated — intentionally messy)
    ├── cleaned_transactions.xlsx     (Excel-cleaned baseline)
    └── customer_segments.xlsx
```

### Data Dictionary (`raw_transactions.csv`)
* `transaction_id` (Integer): Unique identifier for each order (Primary Key).
* `customer_id` (Integer): Unique identifier matching individual customers (Foreign Key).
* `transaction_date` (Timestamp): Date and time when the purchase transaction occurred.
* `order_amount` (Decimal): Total invoice amount of the order in USD ($).
* `item_count` (Integer): Total number of items purchased in this single order.
* `category` (Varchar): Product category tag (e.g. Apparel, Electronics, Home).

> Note: this file does not exist until [docs/02-data-generation.md](#5-docs02-data-generationmd) is run. It is synthetic, but generated with **intentional messiness** (duplicates, invalid rows, inconsistent date formats) so that the Excel cleaning phase has real work to do.
