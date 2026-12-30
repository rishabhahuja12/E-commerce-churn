#!/usr/bin/env python
"""
RetentionOS — E-Commerce Retention BI V1 Dashboard.

Entry paths:
  - Demo (synthetic seed-42 dataset; reads local cleaned workbook or generates in-memory)
  - PostgreSQL (shown automatically when DATABASE_URL or DB_* env vars are configured)
  - Upload (CSV/XLSX matching the canonical transaction schema)
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.database.analytics import (
    is_db_configured,
    load_cohorts_from_postgres,
    load_rfm_from_postgres,
    load_transactions_from_postgres,
)
from src.database.generate_synthetic_data import generate_data
from src.pipeline.churn_predictor import (
    FEATURE_COLUMNS,
    LEAKAGE_NOTE,
    attach_churn_probabilities,
    build_feature_matrix,
    shap_explanations,
    train_models,
)
from src.pipeline.data_quality import TRANSACTION_COLUMNS, clean_transactions, read_transactions
from src.pipeline.eda_analysis import run_eda_on_frame
from src.pipeline.rfm_analysis import (
    DEFAULT_SNAPSHOT,
    SEGMENT_ORDER,
    classify_risk_tier,
    cohort_retention,
    customer_rfm,
    kpis,
)

# ---------------------------------------------------------------------------
# PAGE CONFIG & DESIGN SYSTEM
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RetentionOS — Retention BI",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Outfit:wght@500;600;700&display=swap');

:root {
    --bg: #F8FAFC;
    --surface: #FFFFFF;
    --border: #E2E8F0;
    --border-strong: #CBD5E1;
    --ink: #0F172A;
    --muted: #475569;
    --subtle: #64748B;
    --accent: #0F766E;
    --accent-hover: #0D9488;
    --accent-soft: #F0FDFA;
    --danger: #DC2626;
    --warning: #D97706;
    --success: #059669;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: var(--ink);
}

.stApp {
    background:
        radial-gradient(circle at 12% 0%, rgba(15, 118, 110, 0.06), transparent 42%),
        radial-gradient(circle at 88% 8%, rgba(14, 116, 144, 0.05), transparent 36%),
        var(--bg);
}

#MainMenu, footer { visibility: hidden; }
.stDeployButton { display: none; }

section[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.88);
    backdrop-filter: blur(12px);
    border-right: 1px solid var(--border);
}

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3.5rem;
    max-width: 1240px;
}

h1, h2, h3 {
    font-family: 'Outfit', 'Inter', sans-serif;
    letter-spacing: -0.025em;
    color: var(--ink);
}

.stButton > button {
    border-radius: 10px;
    font-weight: 500;
    font-size: 0.88rem;
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--ink);
    transition: all 0.16s ease;
}
.stButton > button:hover {
    border-color: var(--accent);
    color: var(--accent);
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0F766E 0%, #0D9488 100%);
    color: #FFFFFF;
    border-color: #0F766E;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #115E59 0%, #0F766E 100%);
    color: #FFFFFF;
    border-color: #115E59;
    box-shadow: 0 6px 16px rgba(15, 118, 110, 0.24);
}

[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
[data-testid="stMetric"]:hover {
    border-color: rgba(15, 118, 110, 0.35);
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
}
[data-testid="stMetricLabel"] {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--subtle);
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
[data-testid="stMetricValue"] {
    font-family: 'Outfit', 'Inter', sans-serif;
    font-size: 1.65rem;
    font-weight: 600;
    color: var(--ink);
}

.hero-wrap {
    text-align: center;
    padding: 4.5rem 1.5rem 2.2rem;
    max-width: 680px;
    margin: 0 auto;
}
.hero-eyebrow {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    background: var(--accent-soft);
    border: 1px solid rgba(15, 118, 110, 0.2);
    color: var(--accent);
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 1rem;
}
.hero-logo {
    font-family: 'Outfit', sans-serif;
    font-size: 3.1rem;
    font-weight: 700;
    letter-spacing: -0.04em;
    line-height: 1.05;
    color: var(--ink);
    margin-bottom: 0.9rem;
}
.hero-logo span { color: var(--accent); }
.hero-tagline {
    font-size: 1.05rem;
    color: var(--muted);
    line-height: 1.65;
    margin-bottom: 0.5rem;
}

.feature-card {
    background: rgba(255, 255, 255, 0.9);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.4rem 1.3rem;
    height: 100%;
    transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
}
.feature-card:hover {
    transform: translateY(-2px);
    border-color: rgba(15, 118, 110, 0.35);
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.06);
}
.step-num {
    font-size: 0.7rem;
    font-weight: 700;
    color: var(--accent);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.45rem;
}
.step-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1rem;
    font-weight: 600;
    color: var(--ink);
    margin-bottom: 0.35rem;
}
.step-body {
    font-size: 0.84rem;
    color: var(--muted);
    line-height: 1.55;
}

.source-chip {
    display: inline-block;
    background: var(--accent-soft);
    color: var(--accent);
    border: 1px solid rgba(15, 118, 110, 0.22);
    font-size: 0.7rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 0.45rem;
}
.source-chip.pg {
    background: #EFF6FF;
    color: #1D4ED8;
    border-color: #BFDBFE;
}
.source-chip.upload {
    background: #F5F3FF;
    color: #6D28D9;
    border-color: #DDD6FE;
}

.alert-bar {
    background: linear-gradient(90deg, #FFF7ED 0%, #FFFBEB 100%);
    border: 1px solid #FED7AA;
    border-left: 4px solid #EA580C;
    border-radius: 10px;
    padding: 0.85rem 1.15rem;
    font-size: 0.88rem;
    color: #9A3412;
    margin: 0.75rem 0 1.4rem;
}

.callout {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    font-size: 0.86rem;
    color: var(--muted);
    line-height: 1.65;
}

.sim-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.5rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------
PLAYBOOKS = {
    "Champions":          "VIP loyalty program, early access, referral incentives.",
    "Loyal Customers":    "Cross-sell adjacent categories, tiered volume discounts.",
    "Promising / New":    "14-day onboarding drip, 15% second-order discount.",
    "Needs Attention":    "Time-sensitive flash offer, personal check-in email.",
    "Can't Lose Them":    "High-touch win-back, 25% retention incentive.",
    "At Risk":            "3-touch automated win-back campaign, feedback survey.",
    "Hibernating / Lost": "Quarterly reactivation email or suppress from paid channels.",
}

SEGMENT_COLORS = {
    "Champions":          "#059669",
    "Loyal Customers":    "#0F766E",
    "Promising / New":    "#2563EB",
    "Needs Attention":    "#D97706",
    "Can't Lose Them":    "#EA580C",
    "At Risk":            "#DC2626",
    "Hibernating / Lost": "#64748B",
}

RISK_COLORS = {
    "Low":    "#059669",
    "Medium": "#D97706",
    "High":   "#DC2626",
}

DEMO_CLEAN_PATH = ROOT / "data" / "cleaned_transactions.xlsx"
DEMO_RAW_PATH = ROOT / "data" / "raw_transactions.csv"

SAMPLE_CSV = (
    "transaction_id,customer_id,transaction_date,order_amount,item_count,category\n"
    "100001,1001,2026-06-12 10:15:00,145.50,3,Apparel\n"
    "100002,1001,2026-05-03 14:22:00,89.00,2,Books\n"
    "100003,1002,2026-01-19 09:05:00,210.00,4,Electronics\n"
    "100004,1002,2025-11-10 18:40:00,64.25,1,Beauty\n"
    "100005,1003,2026-06-01 12:00:00,52.00,2,Home & Kitchen\n"
    "100006,1004,2026-02-14 16:30:00,175.00,3,Apparel\n"
)

STATE_DEFAULTS = {
    "screen": "welcome",       # welcome | upload | loading | workspace
    "mode": None,              # demo | postgres | upload
    "nav": "overview",         # overview | segments | churn | cohort | pipeline
    "tx": None,
    "rfm": None,
    "cohort": None,
    "model_res": None,
    "model_error": None,
    "cleaning": {},
    "source_label": "",
    "snapshot_date": DEFAULT_SNAPSHOT.strftime("%Y-%m-%d"),
    "load_error": None,
    "_upload_bytes": None,
    "_upload_name": None,
    "_upload_snapshot": None,
}

for _key, _val in STATE_DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _val


# ---------------------------------------------------------------------------
# ANALYTICS PIPELINE HELPERS (CACHED)
# ---------------------------------------------------------------------------
def _attach_models_and_shap(
    tx: pd.DataFrame,
    rfm: pd.DataFrame,
    snapshot: str,
) -> tuple[pd.DataFrame, dict | None, str | None]:
    model_res = None
    model_error = None
    try:
        model_res = train_models(tx, snapshot)
        xgb = model_res["models"].get("xgboost")
        if xgb is not None:
            feat_df = build_feature_matrix(rfm, tx)[FEATURE_COLUMNS]
            rfm = attach_churn_probabilities(rfm, xgb, feat_df)
            try:
                model_res["shap"] = shap_explanations(
                    xgb, feat_df.head(min(200, len(feat_df)))
                )
            except Exception as exc:
                model_res["shap"] = {"error": str(exc), "global_mean_abs": {}, "local": []}
        else:
            rfm = rfm.copy()
            rfm["ChurnProbability"] = rfm["ChurnEvent"].astype(float)
            rfm["RiskTier"] = rfm["ChurnProbability"].apply(classify_risk_tier)
            model_error = "XGBoost is not installed; showing canonical churn rule indicator."
    except Exception as exc:
        model_error = str(exc)
        rfm = rfm.copy()
        rfm["ChurnProbability"] = rfm["ChurnEvent"].astype(float)
        rfm["RiskTier"] = rfm["ChurnProbability"].apply(classify_risk_tier)
    return rfm, model_res, model_error


@st.cache_data(show_spinner=False)
def load_demo_workspace(snapshot: str = "2026-06-18"):
    """Load local cleaned demo workbook, or generate seed-42 synthetic data in-memory."""
    if DEMO_CLEAN_PATH.exists():
        raw_df = read_transactions(DEMO_CLEAN_PATH)
        origin = "data/cleaned_transactions.xlsx"
    elif DEMO_RAW_PATH.exists():
        raw_df = read_transactions(DEMO_RAW_PATH)
        origin = "data/raw_transactions.csv"
    else:
        _, raw_df = generate_data(write_files=False)
        origin = "in-memory seed-42 generator"

    tx, cleaning = clean_transactions(raw_df)
    rfm = customer_rfm(tx, snapshot)
    cohort = cohort_retention(tx)
    rfm, model_res, model_error = _attach_models_and_shap(tx, rfm, snapshot)
    cleaning["origin"] = origin
    return tx, rfm, cohort, model_res, model_error, cleaning


@st.cache_data(show_spinner=False)
def load_upload_workspace(raw_bytes: bytes, filename: str, snapshot: str):
    """Parse, validate, clean, and analyze an uploaded CSV/Excel file."""
    lower = filename.lower()
    if lower.endswith(".csv"):
        raw_df = pd.read_csv(io.BytesIO(raw_bytes))
    elif lower.endswith((".xlsx", ".xls")):
        raw_df = pd.read_excel(io.BytesIO(raw_bytes))
    else:
        raise ValueError("Unsupported file type. Please upload a .csv, .xlsx, or .xls file.")

    tx, cleaning = clean_transactions(raw_df)
    if len(tx) == 0:
        raise ValueError("No valid transactions remained after cleaning.")
    rfm = customer_rfm(tx, snapshot)
    cohort = cohort_retention(tx)
    rfm, model_res, model_error = _attach_models_and_shap(tx, rfm, snapshot)
    cleaning["origin"] = f"uploaded:{filename}"
    return tx, rfm, cohort, model_res, model_error, cleaning


@st.cache_data(show_spinner=False)
def load_postgres_workspace(snapshot: str = "2026-06-18"):
    """Load canonical RFM, cohorts, and read-only transactions from PostgreSQL."""
    tx_raw = load_transactions_from_postgres()
    tx, cleaning = clean_transactions(tx_raw)
    sql_rfm = load_rfm_from_postgres(snapshot)
    sql_cohorts = load_cohorts_from_postgres()

    rfm = sql_rfm.rename(columns={
        "recency": "Recency",
        "frequency": "Frequency",
        "monetary": "Monetary",
        "rfm_score": "RFM_Score",
        "rfm_segment": "Segment",
        "churn_event": "ChurnEvent",
    }).copy()
    rfm["Recency"] = rfm["Recency"].astype(int)
    rfm["Frequency"] = rfm["Frequency"].astype(int)
    rfm["Monetary"] = rfm["Monetary"].astype(float)
    rfm["ChurnEvent"] = rfm["ChurnEvent"].astype(int)
    rfm["R_score"] = rfm["RFM_Score"].astype(str).str[0].astype(int)
    rfm["F_score"] = rfm["RFM_Score"].astype(str).str[1].astype(int)
    rfm["M_score"] = rfm["RFM_Score"].astype(str).str[2].astype(int)

    cohort = sql_cohorts.copy()
    cohort["cohort_month"] = pd.to_datetime(cohort["cohort_month"]).dt.strftime("%Y-%m")
    cohort["retention_rate"] = cohort["retention_rate"].astype(float)

    rfm, model_res, model_error = _attach_models_and_shap(tx, rfm, snapshot)
    cleaning["origin"] = "PostgreSQL (raw_transactions)"
    return tx, rfm, cohort, model_res, model_error, cleaning


def _segments_excel_bytes(rfm: pd.DataFrame) -> bytes:
    """Build canonical Excel download with exact required columns."""
    out = rfm.rename(columns={"customer_id": "CustomerID"}).copy()
    if "ChurnProbability" not in out.columns:
        out["ChurnProbability"] = out["ChurnEvent"].astype(float)
    cols = ["CustomerID", "Recency", "Frequency", "Monetary", "Segment", "ChurnProbability"]
    buf = io.BytesIO()
    out[cols].to_excel(buf, index=False, sheet_name="Customer Segments", engine="openpyxl")
    return buf.getvalue()


def _eda_json_bytes(tx: pd.DataFrame, snapshot: str) -> bytes:
    eda = run_eda_on_frame(tx, snapshot)
    return json.dumps(eda, indent=2).encode("utf-8")


def _model_json_bytes(model_res: dict) -> bytes:
    serializable = {k: v for k, v in model_res.items() if k not in {"models", "customer_outputs"}}
    return json.dumps(serializable, indent=2).encode("utf-8")


# ---------------------------------------------------------------------------
# UI HELPERS
# ---------------------------------------------------------------------------
def _go(screen: str, **kwargs) -> None:
    st.session_state["screen"] = screen
    for k, v in kwargs.items():
        st.session_state[k] = v
    st.rerun()


def _nav(page: str) -> None:
    st.session_state["nav"] = page
    st.rerun()


def _reset_workspace() -> None:
    for key, val in STATE_DEFAULTS.items():
        st.session_state[key] = val
    st.rerun()


def _fmt_usd(v: float) -> str:
    return f"${v:,.0f}"


def _fmt_pct(v: float) -> str:
    return f"{v:.1%}"


def _fmt_num(v: float) -> str:
    return f"{v:,.0f}"


def _source_badge(mode: str | None) -> str:
    if mode == "postgres":
        return '<div class="source-chip pg">PostgreSQL Live</div>'
    if mode == "upload":
        return '<div class="source-chip upload">Uploaded Dataset</div>'
    return '<div class="source-chip">Demo · Synthetic</div>'


def _quantile_score(value: float, series: pd.Series, higher_is_better: bool) -> int:
    edges = np.quantile(series.astype(float), [0.2, 0.4, 0.6, 0.8])
    bucket = int(np.searchsorted(edges, value, side="right")) + 1  # 1..5 ascending
    return bucket if higher_is_better else 6 - bucket


# ---------------------------------------------------------------------------
# SCREEN: WELCOME
# ---------------------------------------------------------------------------
def render_welcome():
    db_ready = is_db_configured()
    st.markdown("""
    <div class="hero-wrap">
        <div class="hero-eyebrow">Retention BI V1</div>
        <div class="hero-logo">Retention<span>OS</span></div>
        <div class="hero-tagline">
            RFM segmentation, cohort retention curves, and explainable churn scoring
            built on a single canonical metrics catalog.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if db_ready:
        _, c_pg, c_demo, c_up, _ = st.columns([1.2, 1.6, 1.6, 1.6, 1.2])
        with c_pg:
            if st.button("Connect PostgreSQL", type="primary", use_container_width=True):
                _go("loading", mode="postgres", load_error=None)
        with c_demo:
            if st.button("Explore Demo", use_container_width=True):
                _go("loading", mode="demo", load_error=None)
        with c_up:
            if st.button("Upload Your Data", use_container_width=True):
                _go("upload", mode="upload", load_error=None)
    else:
        _, c_demo, c_gap, c_up, _ = st.columns([1.8, 1.6, 0.25, 1.6, 1.8])
        with c_demo:
            if st.button("Explore Demo", type="primary", use_container_width=True):
                _go("loading", mode="demo", load_error=None)
        with c_up:
            if st.button("Upload Your Data", use_container_width=True):
                _go("upload", mode="upload", load_error=None)

    st.markdown("<div style='height: 2.5rem'></div>", unsafe_allow_html=True)

    st.markdown(
        "<p style='text-align:center; font-size:0.75rem; color:#64748B; font-weight:600; "
        "text-transform:uppercase; letter-spacing:0.08em; margin-bottom:1rem;'>How it works</p>",
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="feature-card">
            <div class="step-num">Step 1</div>
            <div class="step-title">Connect transaction data</div>
            <div class="step-body">Explore the seed-42 synthetic dataset, connect PostgreSQL via DATABASE_URL, or upload your own CSV/Excel ledger.</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="feature-card">
            <div class="step-num">Step 2</div>
            <div class="step-title">Canonical analytics & ML</div>
            <div class="step-body">Computes RFM quintiles, 7 behavioral segments, monthly cohort retention, Logistic Regression baseline, XGBoost, and live SHAP attributions.</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="feature-card">
            <div class="step-num">Step 3</div>
            <div class="step-title">Act & export safely</div>
            <div class="step-body">Filter segments across every view, simulate churn risk in real time, and export PII-free Excel/CSV/JSON artifacts straight from your session.</div>
        </div>""", unsafe_allow_html=True)

    st.markdown(
        "<p style='text-align:center; font-size:0.78rem; color:#94A3B8; margin-top:2.8rem;'>"
        "Retention BI V1 · PostgreSQL + Pandas + XGBoost + SHAP + Altair · No PII surfaced in UI or exports</p>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# SCREEN: UPLOAD
# ---------------------------------------------------------------------------
def render_upload():
    _, center, _ = st.columns([1, 2.2, 1])
    with center:
        if st.button("← Back"):
            _go("welcome")

        st.markdown("## Upload your transaction data")
        st.write("Upload a CSV or Excel file containing all six canonical columns below.")
        st.code(", ".join(TRANSACTION_COLUMNS), language="text")

        st.download_button(
            "Download sample CSV template",
            SAMPLE_CSV.encode("utf-8"),
            "sample_transactions.csv",
            "text/csv",
        )

        snapshot = st.date_input(
            "Snapshot date",
            value=DEFAULT_SNAPSHOT.date(),
            help="Reference date used to calculate Recency (days since last purchase).",
        )

        uploaded = st.file_uploader(
            "Drop a .csv, .xlsx, or .xls file",
            type=["csv", "xlsx", "xls"],
        )

        if uploaded is not None:
            if st.button("Run Analysis", type="primary", use_container_width=True):
                st.session_state["_upload_bytes"] = uploaded.read()
                st.session_state["_upload_name"] = uploaded.name
                st.session_state["_upload_snapshot"] = snapshot.strftime("%Y-%m-%d")
                _go("loading", mode="upload", load_error=None)

        st.divider()
        st.caption("Prefer not to upload a file right now?")
        if st.button("Try Demo Dataset instead"):
            _go("loading", mode="demo", load_error=None)


# ---------------------------------------------------------------------------
# SCREEN: LOADING
# ---------------------------------------------------------------------------
def render_loading():
    mode = st.session_state["mode"]
    progress = st.progress(10, text="Loading transaction dataset…")

    try:
        if mode == "postgres":
            snapshot = st.session_state.get("snapshot_date", DEFAULT_SNAPSHOT.strftime("%Y-%m-%d"))
            progress.progress(40, text="Querying PostgreSQL RFM, cohorts, and transactions…")
            tx, rfm, cohort, model_res, model_error, cleaning = load_postgres_workspace(snapshot)
            source_label = f"PostgreSQL · {len(rfm):,} customers"
        elif mode == "upload":
            raw_bytes = st.session_state.get("_upload_bytes")
            name = st.session_state.get("_upload_name", "upload.csv")
            snapshot = st.session_state.get("_upload_snapshot", DEFAULT_SNAPSHOT.strftime("%Y-%m-%d"))
            if not raw_bytes:
                raise ValueError("No uploaded file found in session. Please upload again.")
            progress.progress(40, text=f"Cleaning and validating {name}…")
            tx, rfm, cohort, model_res, model_error, cleaning = load_upload_workspace(raw_bytes, name, snapshot)
            source_label = f"{name} · {len(rfm):,} customers"
        else:
            snapshot = DEFAULT_SNAPSHOT.strftime("%Y-%m-%d")
            progress.progress(40, text="Running RFM, cohorts, XGBoost, and SHAP on demo dataset…")
            tx, rfm, cohort, model_res, model_error, cleaning = load_demo_workspace(snapshot)
            source_label = f"Synthetic demo · {len(rfm):,} customers"
        progress.progress(100, text="Ready.")
    except Exception as exc:
        progress.empty()
        st.error(f"Could not load data: {exc}")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("← Back to Welcome", use_container_width=True):
                _reset_workspace()
        with c2:
            if mode != "demo" and st.button("Use Demo Dataset instead", type="primary", use_container_width=True):
                _go("loading", mode="demo", load_error=None)
        return

    st.session_state.update({
        "tx": tx,
        "rfm": rfm,
        "cohort": cohort,
        "model_res": model_res,
        "model_error": model_error,
        "cleaning": cleaning,
        "source_label": source_label,
        "snapshot_date": snapshot,
        "nav": "overview",
    })
    _go("workspace")


# ---------------------------------------------------------------------------
# SIDEBAR NAVIGATION & GLOBAL FILTERS
# ---------------------------------------------------------------------------
def render_sidebar():
    with st.sidebar:
        st.markdown(
            "<div style='font-family:Outfit,sans-serif; font-size:1.15rem; font-weight:700; "
            "letter-spacing:-0.02em; color:#0F172A; padding-top:0.25rem;'>"
            "◈ Retention<span style='color:#0F766E;'>OS</span></div>",
            unsafe_allow_html=True,
        )
        st.markdown(_source_badge(st.session_state["mode"]), unsafe_allow_html=True)
        st.caption(f"{st.session_state['source_label']} · Snapshot {st.session_state['snapshot_date']}")

        st.divider()

        pages = [
            ("overview", "Overview"),
            ("segments", "Customer Segments"),
            ("churn", "Churn AI"),
            ("cohort", "Cohort Retention"),
            ("pipeline", "Data Pipeline"),
        ]
        current = st.session_state["nav"]
        for key, label in pages:
            btn_type = "primary" if current == key else "secondary"
            if st.button(label, key=f"nav_{key}", type=btn_type, use_container_width=True):
                _nav(key)

        st.divider()
        st.markdown("**Global Filters**")
        selected_segs = st.multiselect(
            "Segments",
            SEGMENT_ORDER,
            default=SEGMENT_ORDER,
            placeholder="All segments",
        )
        selected_tiers = st.multiselect(
            "Risk tier",
            ["Low", "Medium", "High"],
            default=["Low", "Medium", "High"],
            placeholder="All risk tiers",
        )

        st.divider()
        if st.button("← Start over", use_container_width=True):
            _reset_workspace()

        return selected_segs, selected_tiers


# ---------------------------------------------------------------------------
# WORKSPACE PAGE: OVERVIEW
# ---------------------------------------------------------------------------
def page_overview(filtered_rfm, filtered_tx, full_rfm, mode):
    st.markdown(_source_badge(mode), unsafe_allow_html=True)
    st.markdown("## Executive Overview")
    filter_note = (
        f"Filtered to **{len(filtered_rfm):,}** of **{len(full_rfm):,}** customers."
        if len(filtered_rfm) != len(full_rfm)
        else f"Portfolio snapshot across **{len(full_rfm):,}** active customers."
    )
    st.caption(filter_note)

    metrics = kpis(filtered_rfm)
    at_risk_count = int(filtered_rfm["Segment"].isin(["At Risk", "Can't Lose Them"]).sum())
    rar = metrics["revenue_at_risk"]

    st.markdown(
        f'<div class="alert-bar"><b>Revenue at risk:</b> {at_risk_count:,} accounts in '
        f'<i>At Risk</i> and <i>Can\'t Lose Them</i> represent <b>{_fmt_usd(rar)}</b> '
        f'in active revenue exposure.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("**Financial Health**")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Gross Revenue", _fmt_usd(metrics["revenue"]), f"{len(filtered_tx):,} orders")
    k2.metric("Active Customers", _fmt_num(metrics["customers"]))
    k3.metric("Avg Order Value", f"${metrics['aov']:,.2f}")
    k4.metric("Customer LTV", f"${metrics['ltv']:,.2f}")

    st.markdown("**Retention & Churn**")
    r1, r2, r3 = st.columns(3)
    r1.metric("Churn Rate", _fmt_pct(metrics["churn_rate"]), "eligible repeat buyers (F ≥ 2)")
    r2.metric("Repeat Purchase Rate", _fmt_pct(metrics["repeat_purchase_rate"]))
    champs_rev = float(filtered_rfm.loc[filtered_rfm["Segment"] == "Champions", "Monetary"].sum())
    share = champs_rev / metrics["revenue"] if metrics["revenue"] else 0.0
    r3.metric("Champions Revenue", _fmt_usd(champs_rev), f"{share:.0%} of filtered GMV")

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Revenue by Segment**")
        seg_df = filtered_rfm.groupby("Segment", as_index=False).agg(
            Revenue=("Monetary", "sum"),
            Customers=("customer_id", "count"),
        )
        chart = (
            alt.Chart(seg_df)
            .mark_bar(cornerRadiusEnd=5)
            .encode(
                x=alt.X("Revenue:Q", title="Revenue ($)", axis=alt.Axis(format="$,.0f")),
                y=alt.Y("Segment:N", sort=SEGMENT_ORDER, title=""),
                color=alt.Color(
                    "Segment:N",
                    scale=alt.Scale(
                        domain=SEGMENT_ORDER,
                        range=[SEGMENT_COLORS[s] for s in SEGMENT_ORDER],
                    ),
                    legend=None,
                ),
                tooltip=[
                    "Segment:N",
                    alt.Tooltip("Revenue:Q", format="$,.2f"),
                    alt.Tooltip("Customers:Q", format=","),
                ],
            )
            .properties(height=290)
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(chart, use_container_width=True)

    with c2:
        st.markdown("**Monthly Revenue Trend**")
        tx_m = filtered_tx.copy()
        tx_m["month"] = pd.to_datetime(tx_m["transaction_date"]).dt.to_period("M").astype(str)
        mrr = (
            tx_m.groupby("month", as_index=False)
            .agg(Revenue=("order_amount", "sum"), Orders=("transaction_id", "nunique"))
            .sort_values("month")
        )
        line = (
            alt.Chart(mrr)
            .mark_area(
                line={"color": "#0F766E", "strokeWidth": 2.2},
                color=alt.Gradient(
                    gradient="linear",
                    stops=[
                        alt.GradientStop(color="rgba(15, 118, 110, 0.22)", offset=0),
                        alt.GradientStop(color="rgba(15, 118, 110, 0.0)", offset=1),
                    ],
                    x1=1, x2=1, y1=1, y2=0,
                ),
            )
            .encode(
                x=alt.X("month:N", title="Month", axis=alt.Axis(labelAngle=-35)),
                y=alt.Y("Revenue:Q", title="Revenue ($)", axis=alt.Axis(format="$,.0f")),
                tooltip=[
                    "month:N",
                    alt.Tooltip("Revenue:Q", format="$,.2f"),
                    alt.Tooltip("Orders:Q", format=","),
                ],
            )
            .properties(height=290)
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(line, use_container_width=True)


# ---------------------------------------------------------------------------
# WORKSPACE PAGE: CUSTOMER SEGMENTS
# ---------------------------------------------------------------------------
def page_segments(filtered_rfm):
    st.markdown("## Customer Segments")
    st.caption(
        "Canonical RFM quintile segmentation (lower Recency = higher R score; higher Frequency/Monetary = higher F/M scores)."
    )

    scatter = (
        alt.Chart(filtered_rfm)
        .mark_circle(opacity=0.68)
        .encode(
            x=alt.X("Recency:Q", title="Recency (days since last order)", scale=alt.Scale(zero=False)),
            y=alt.Y("Frequency:Q", title="Frequency (orders)", scale=alt.Scale(zero=False)),
            size=alt.Size("Monetary:Q", scale=alt.Scale(range=[24, 520]), legend=None),
            color=alt.Color(
                "Segment:N",
                scale=alt.Scale(
                    domain=SEGMENT_ORDER,
                    range=[SEGMENT_COLORS[s] for s in SEGMENT_ORDER],
                ),
                title="Segment",
            ),
            tooltip=[
                "customer_id:N",
                "Segment:N",
                "RFM_Score:N",
                alt.Tooltip("Recency:Q", title="Recency (d)"),
                alt.Tooltip("Frequency:Q", title="Orders"),
                alt.Tooltip("Monetary:Q", title="Spend", format="$,.2f"),
                alt.Tooltip("ChurnProbability:Q", title="Churn prob", format=".1%"),
            ],
        )
        .properties(height=380)
        .interactive()
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(scatter, use_container_width=True)

    st.divider()
    st.markdown("**Segment Performance & Playbooks**")
    total_rev = filtered_rfm["Monetary"].sum()
    matrix = filtered_rfm.groupby("Segment", as_index=False).agg(
        Customers=("customer_id", "count"),
        Revenue=("Monetary", "sum"),
        Avg_Recency=("Recency", "mean"),
        Avg_Orders=("Frequency", "mean"),
        Avg_Spend=("Monetary", "mean"),
    )
    matrix["% of Base"] = matrix["Customers"] / len(filtered_rfm)
    matrix["% of Revenue"] = matrix["Revenue"] / total_rev if total_rev else 0.0
    matrix["Playbook"] = matrix["Segment"].map(PLAYBOOKS)
    order_map = {s: i for i, s in enumerate(SEGMENT_ORDER)}
    matrix = matrix.sort_values("Segment", key=lambda col: col.map(order_map))

    st.dataframe(
        matrix.style.format({
            "Revenue": "${:,.2f}",
            "Avg_Spend": "${:,.2f}",
            "Avg_Recency": "{:.0f}d",
            "Avg_Orders": "{:.1f}",
            "% of Base": "{:.1%}",
            "% of Revenue": "{:.1%}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.markdown(f"**Customer Directory (No PII)** — {len(filtered_rfm):,} customers")
    cols = ["customer_id", "Recency", "Frequency", "Monetary", "RFM_Score", "Segment", "ChurnProbability", "RiskTier"]
    cols_present = [c for c in cols if c in filtered_rfm.columns]
    st.dataframe(
        filtered_rfm[cols_present]
        .sort_values("Monetary", ascending=False)
        .style.format({"Monetary": "${:,.2f}", "ChurnProbability": "{:.1%}"}),
        use_container_width=True,
        hide_index=True,
    )

    d1, d2 = st.columns([1, 1])
    with d1:
        st.download_button(
            "Export Filtered CSV",
            filtered_rfm[cols_present].to_csv(index=False).encode("utf-8"),
            "customer_segments_filtered.csv",
            "text/csv",
        )
    with d2:
        st.download_button(
            "Export Canonical Excel (.xlsx)",
            _segments_excel_bytes(filtered_rfm),
            "customer_segments.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


# ---------------------------------------------------------------------------
# WORKSPACE PAGE: CHURN AI
# ---------------------------------------------------------------------------
def page_churn(filtered_rfm, full_rfm, model_res, model_error):
    st.markdown("## Churn AI")
    st.caption(
        "XGBoost primary classifier benchmarked against Logistic Regression on identical stratified splits (no PII features)."
    )

    if model_res and "xgboost" in model_res and "error" not in model_res["xgboost"]:
        xgb = model_res["xgboost"]
        base = model_res["baseline"]
        imb = model_res["imbalance"]
        thresh = model_res.get("threshold", base.get("threshold", 0.5))
        thresh_src = model_res.get("threshold_source", "oof")

        st.markdown("**Model Governance (Full Evaluation Split)**")
        m1, m2, m3, m4 = st.columns(4)
        xgb_cv = xgb.get("cv_roc_auc")
        base_cv = base.get("cv_roc_auc")
        m1.metric(
            "XGBoost ROC-AUC",
            f"{xgb['roc_auc']:.4f}",
            f"CV {xgb_cv['mean']:.4f}" if xgb_cv else f"P {xgb['precision']:.0%} · R {xgb['recall']:.0%}",
        )
        m2.metric(
            "Baseline ROC-AUC",
            f"{base['roc_auc']:.4f}",
            f"CV {base_cv['mean']:.4f}" if base_cv else "Logistic Regression",
        )
        m3.metric(
            "Imbalance Ratio",
            f"{imb['ratio_negative_to_positive']:.2f} : 1",
            "class_weight / scale_pos_weight",
        )
        m4.metric(
            "Decision Threshold",
            f"{thresh:.3f}",
            thresh_src.replace("_", " "),
        )
        st.info(f"**V1 Model Limitation:** {LEAKAGE_NOTE}")
    else:
        st.warning(model_error or "Churn model is unavailable for this dataset.")

    st.divider()
    st.markdown("**Live Churn Simulator**")
    st.caption("Adjust behavioral inputs to query the trained XGBoost model using real dataset quintile edges.")

    has_xgb = bool(model_res and "models" in model_res and "xgboost" in model_res["models"])
    s1, s2 = st.columns([1.1, 1])
    with s1:
        max_r = max(300, int(full_rfm["Recency"].max()))
        max_f = max(25, int(full_rfm["Frequency"].max()))
        max_m = max(3000, int(full_rfm["Monetary"].max()))
        sim_r = st.slider("Recency (days since last order)", 0, max_r, min(75, max_r))
        sim_f = st.slider("Frequency (total orders)", 1, max_f, min(4, max_f))
        sim_m = st.slider("Monetary (total spend $)", 10, max_m, min(450, max_m), step=10)
        sim_gap = st.slider("Avg days between orders", 0, 180, 30)

    with s2:
        r_sc = _quantile_score(sim_r, full_rfm["Recency"], higher_is_better=False)
        f_sc = _quantile_score(sim_f, full_rfm["Frequency"], higher_is_better=True)
        m_sc = _quantile_score(sim_m, full_rfm["Monetary"], higher_is_better=True)
        sim_input = pd.DataFrame([{
            "Recency": sim_r,
            "Frequency": sim_f,
            "Monetary": sim_m,
            "avg_order_value": sim_m / sim_f,
            "purchase_interval_avg": 0.0 if sim_f == 1 else float(sim_gap),
            "R_score": r_sc,
            "F_score": f_sc,
            "M_score": m_sc,
        }])[FEATURE_COLUMNS]

        if has_xgb:
            prob = float(model_res["models"]["xgboost"].predict_proba(sim_input)[0, 1])
            tier = classify_risk_tier(prob)
            color = RISK_COLORS[tier]
            if f_sc >= 4 and r_sc <= 2:
                pb = PLAYBOOKS["Can't Lose Them"]
            elif r_sc <= 2 and f_sc == 3:
                pb = PLAYBOOKS["At Risk"]
            elif r_sc == 3 and f_sc == 3:
                pb = PLAYBOOKS["Needs Attention"]
            elif r_sc >= 4 and f_sc >= 4:
                pb = PLAYBOOKS["Champions"]
            elif r_sc >= 4 and f_sc <= 2:
                pb = PLAYBOOKS["Promising / New"]
            elif r_sc >= 3 and f_sc >= 3:
                pb = PLAYBOOKS["Loyal Customers"]
            else:
                pb = PLAYBOOKS["Hibernating / Lost"]

            st.markdown(
                f'<div class="sim-card">'
                f'<div style="font-size:0.72rem;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:0.06em;">'
                f'Predicted Churn Probability</div>'
                f'<div style="font-family:Outfit,sans-serif;font-size:3rem;font-weight:700;color:{color};line-height:1.1;margin-top:0.25rem;">'
                f'{prob:.1%}</div>'
                f'<div style="font-size:0.88rem;font-weight:600;color:{color};margin-bottom:0.85rem;">{tier} Risk</div>'
                f'<div style="font-size:0.82rem;color:#475569;margin-bottom:0.65rem;">'
                f'RFM quintiles: <b>{r_sc}{f_sc}{m_sc}</b> · AOV: <b>${sim_m / sim_f:,.2f}</b></div>'
                f'<div style="font-size:0.83rem;color:#334155;line-height:1.55;">'
                f'<b>Recommended Playbook:</b><br>{pb}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.warning("Live simulator requires a trained XGBoost model.")

    st.divider()
    fc1, fc2 = st.columns(2)
    with fc1:
        st.markdown("**Global Feature Importance (Live SHAP)**")
        shap_info = (model_res or {}).get("shap") or {}
        shap_map = shap_info.get("global_mean_abs") or {}
        if shap_map:
            shap_df = pd.DataFrame([
                {"Feature": feat, "Importance": float(val)}
                for feat, val in shap_map.items()
            ])
            shap_chart = (
                alt.Chart(shap_df)
                .mark_bar(cornerRadiusEnd=5, color="#0F766E")
                .encode(
                    x=alt.X("Importance:Q", title="Mean |SHAP|"),
                    y=alt.Y("Feature:N", sort="-x", title=""),
                    tooltip=["Feature:N", alt.Tooltip("Importance:Q", format=".4f")],
                )
                .properties(height=260)
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(shap_chart, use_container_width=True)
            st.caption(f"Computed from {shap_info.get('sample_rows', 0)} customer records.")
        else:
            st.warning(shap_info.get("error") or "SHAP explanations are unavailable.")

    with fc2:
        st.markdown("**Filtered Revenue by Risk Tier**")
        tier_df = filtered_rfm.groupby("RiskTier", as_index=False).agg(
            Revenue=("Monetary", "sum"),
            Customers=("customer_id", "count"),
        )
        tier_chart = (
            alt.Chart(tier_df)
            .mark_bar(cornerRadiusEnd=5)
            .encode(
                x=alt.X("Revenue:Q", title="Revenue ($)", axis=alt.Axis(format="$,.0f")),
                y=alt.Y("RiskTier:N", sort=["Low", "Medium", "High"], title=""),
                color=alt.Color(
                    "RiskTier:N",
                    scale=alt.Scale(
                        domain=["Low", "Medium", "High"],
                        range=[RISK_COLORS["Low"], RISK_COLORS["Medium"], RISK_COLORS["High"]],
                    ),
                    legend=None,
                ),
                tooltip=[
                    "RiskTier:N",
                    alt.Tooltip("Revenue:Q", format="$,.2f"),
                    alt.Tooltip("Customers:Q", format=","),
                ],
            )
            .properties(height=260)
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(tier_chart, use_container_width=True)

    st.divider()
    st.markdown("**Top 50 Highest-Risk Accounts (Filtered)**")
    queue = (
        filtered_rfm[filtered_rfm["RiskTier"] == "High"]
        .sort_values("Monetary", ascending=False)
        .head(50)
        .copy()
    )
    if queue.empty:
        st.info("No High-risk customers match the active filters.")
    else:
        queue["Playbook"] = queue["Segment"].map(PLAYBOOKS)
        cols = ["customer_id", "Segment", "Recency", "Frequency", "Monetary", "ChurnProbability", "Playbook"]
        st.dataframe(
            queue[cols].style.format({
                "Monetary": "${:,.2f}",
                "ChurnProbability": "{:.1%}",
                "Recency": "{}d",
            }),
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# WORKSPACE PAGE: COHORT RETENTION
# ---------------------------------------------------------------------------
def page_cohort(cohort: pd.DataFrame, filtered_count: int, total_count: int):
    st.markdown("## Cohort Retention")
    caption = "Each row is an acquisition cohort (month of first purchase). Cells show % active in subsequent months."
    if filtered_count != total_count:
        caption += f" (Filtered to {filtered_count:,} of {total_count:,} customers.)"
    st.caption(caption)

    pivoted = cohort.pivot(index="cohort_month", columns="month_index", values="retention_rate").sort_index()
    st.markdown("**Monthly Retention Heatmap (%)**")
    st.dataframe(
        pivoted.style.format("{:.0%}", na_rep="—").background_gradient(cmap="YlGn", vmin=0, vmax=1, axis=None),
        use_container_width=True,
    )

    st.divider()
    dc1, dc2 = st.columns([1.2, 1])
    avg_decay = cohort.groupby("month_index", as_index=False)["retention_rate"].mean().sort_values("month_index")

    with dc1:
        st.markdown("**Average Retention Decay Curve**")
        decay_chart = (
            alt.Chart(avg_decay)
            .mark_line(
                point=alt.OverlayMarkDef(color="#0F766E", size=50),
                color="#0F766E",
                strokeWidth=2.4,
            )
            .encode(
                x=alt.X("month_index:Q", title="Months since acquisition"),
                y=alt.Y(
                    "retention_rate:Q",
                    title="Avg retention rate",
                    axis=alt.Axis(format=".0%"),
                    scale=alt.Scale(domain=[0, 1]),
                ),
                tooltip=["month_index:Q", alt.Tooltip("retention_rate:Q", format=".1%")],
            )
            .properties(height=270)
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(decay_chart, use_container_width=True)

    with dc2:
        st.markdown("**Live Cohort Summary**")
        decay_map = dict(zip(avg_decay["month_index"].astype(int), avg_decay["retention_rate"].astype(float)))
        lines = []
        for month, label in [(1, "Month 1"), (3, "Month 3"), (6, "Month 6"), (12, "Month 12")]:
            if month in decay_map:
                lines.append(f"<b>{label} avg retention:</b> {decay_map[month]:.1%}")
        if not lines:
            lines.append("Single-month dataset — upload multi-month transactions to track decay.")
        else:
            m1_drop = 1.0 - decay_map[1] if 1 in decay_map else None
            if m1_drop is not None:
                lines.append(
                    f"<br><b>Month 0 → Month 1 drop-off:</b> {m1_drop:.1%} — highest-leverage window for onboarding retention."
                )
            lines.append(
                f"<br><b>Cohorts tracked:</b> {cohort['cohort_month'].nunique()} monthly cohorts spanning "
                f"Month 0 to Month {int(cohort['month_index'].max())}."
            )
        st.markdown(f'<div class="callout">{"<br>".join(lines)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# WORKSPACE PAGE: DATA PIPELINE & ARTIFACTS
# ---------------------------------------------------------------------------
def page_pipeline(tx, rfm, cleaning, model_res, model_error, snapshot, mode):
    st.markdown("## Data Pipeline & Exports")
    st.caption(f"Source origin: `{cleaning.get('origin', mode)}` · Snapshot date: `{snapshot}`")

    st.markdown("**Ingestion & Cleaning Audit**")
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Rows Ingested", _fmt_num(cleaning.get("rows_before", len(tx))))
    t2.metric("Duplicates Removed", _fmt_num(cleaning.get("duplicate_ids_removed", 0)))
    t3.metric("Invalid Amounts", _fmt_num(cleaning.get("invalid_amounts_removed", 0)))
    t4.metric("Clean Fact Rows", _fmt_num(len(tx)))

    st.divider()
    st.markdown("**Database Connectivity**")
    if mode == "postgres":
        st.success("Connected live to PostgreSQL (`raw_transactions` read-only, canonical RFM & cohort SQL queries).")
    elif is_db_configured():
        st.info("PostgreSQL environment variables are configured. Return to Welcome → Connect PostgreSQL to query it.")
    else:
        st.info("Running without `DATABASE_URL` — using local/in-memory or uploaded data.")

    st.divider()
    st.markdown("**Model Training Summary**")
    if model_res and "xgboost" in model_res and "error" not in model_res["xgboost"]:
        xgb = model_res["xgboost"]
        base = model_res["baseline"]
        imb = model_res["imbalance"]
        split = model_res.get("split", {})
        st.markdown(
            f'<div class="callout">'
            f'<b>XGBoost (primary):</b> ROC-AUC {xgb["roc_auc"]:.4f} · AP {xgb["average_precision"]:.4f} · '
            f'Precision {xgb["precision"]:.1%} · Recall {xgb["recall"]:.1%}<br>'
            f'<b>Logistic Regression (baseline):</b> ROC-AUC {base["roc_auc"]:.4f} · AP {base["average_precision"]:.4f} · '
            f'Precision {base["precision"]:.1%} · Recall {base["recall"]:.1%}<br>'
            f'<b>Threshold:</b> {model_res.get("threshold", 0.5):.4f} ({model_res.get("threshold_source", "oof")})<br>'
            f'<b>Class imbalance:</b> {imb["negative"]:,} active vs {imb["positive"]:,} churned '
            f'({imb["ratio_negative_to_positive"]:.2f}:1) — balanced class weighting / <code>scale_pos_weight</code>.<br>'
            f'<b>Split:</b> {split.get("train_rows", 0):,} train / {split.get("test_rows", 0):,} test · '
            f'stratified · <code>random_state=42</code> · No PII features.'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.warning(model_error or "Model results are unavailable.")

    st.divider()
    st.markdown("**Session Artifact Exports (Generated Live)**")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "Customer Segments (.xlsx)",
            _segments_excel_bytes(rfm),
            "customer_segments.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "EDA & Stats (.json)",
            _eda_json_bytes(tx, snapshot),
            "eda_results.json",
            "application/json",
            use_container_width=True,
        )
    with d3:
        if model_res:
            st.download_button(
                "Churn Model Report (.json)",
                _model_json_bytes(model_res),
                "churn_model_results.json",
                "application/json",
                use_container_width=True,
            )


# ---------------------------------------------------------------------------
# WORKSPACE SHELL & ROUTER
# ---------------------------------------------------------------------------
def render_workspace():
    selected_segs, selected_tiers = render_sidebar()
    rfm = st.session_state["rfm"]
    tx = st.session_state["tx"]
    cohort = st.session_state["cohort"]
    model_res = st.session_state["model_res"]
    model_error = st.session_state["model_error"]
    cleaning = st.session_state["cleaning"] or {}
    mode = st.session_state["mode"]
    snapshot = st.session_state["snapshot_date"]

    filtered_rfm = rfm[rfm["Segment"].isin(selected_segs) & rfm["RiskTier"].isin(selected_tiers)]
    nav = st.session_state["nav"]

    if nav != "pipeline" and filtered_rfm.empty:
        st.warning("No customers match the selected sidebar filters. Select at least one segment and risk tier.")
        return

    if len(filtered_rfm) == len(rfm):
        filtered_tx = tx
        filtered_cohort = cohort
    else:
        filtered_tx = tx[tx["customer_id"].isin(filtered_rfm["customer_id"])]
        filtered_cohort = cohort_retention(filtered_tx)

    if nav == "overview":
        page_overview(filtered_rfm, filtered_tx, rfm, mode)
    elif nav == "segments":
        page_segments(filtered_rfm)
    elif nav == "churn":
        page_churn(filtered_rfm, rfm, model_res, model_error)
    elif nav == "cohort":
        page_cohort(filtered_cohort, len(filtered_rfm), len(rfm))
    elif nav == "pipeline":
        page_pipeline(tx, rfm, cleaning, model_res, model_error, snapshot, mode)


def main():
    screen = st.session_state["screen"]
    if screen == "welcome":
        render_welcome()
    elif screen == "upload":
        render_upload()
    elif screen == "loading":
        render_loading()
    elif screen == "workspace":
        render_workspace()
    else:
        _reset_workspace()


if __name__ == "__main__":
    main()
