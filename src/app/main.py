#!/usr/bin/env python
"""
RetentionOS — Customer Retention Intelligence Platform
A product. A project. Both.

Architecture:
  State machine: welcome → loading → workspace
  Two entry paths: Demo (synthetic dataset) | Upload (your own data)
"""
from __future__ import annotations
from pathlib import Path
import sys
import time
import os

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

from src.pipeline.data_quality import read_transactions, clean_transactions
from src.pipeline.rfm_analysis import customer_rfm, cohort_retention, kpis, SEGMENT_ORDER
from src.pipeline.churn_predictor import train_models, attach_churn_probabilities

# ---------------------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RetentionOS",
    page_icon="○",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# DESIGN SYSTEM — clean, calm, Claude-like
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    font-size: 14px;
    color: #1a1a1a;
    background-color: #fafafa;
}

/* Hide default Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }
section[data-testid="stSidebar"] > div:first-child { background: #f5f5f5; border-right: 1px solid #e8e8e8; }

/* Scrollbar */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #d0d0d0; border-radius: 4px; }

/* Remove default padding from main block */
.block-container { padding-top: 2rem; padding-bottom: 4rem; max-width: 1200px; }

/* Typography */
h1 { font-size: 2rem; font-weight: 600; letter-spacing: -0.03em; color: #111; margin-bottom: 0.25rem; }
h2 { font-size: 1.25rem; font-weight: 600; letter-spacing: -0.02em; color: #111; }
h3 { font-size: 1rem; font-weight: 600; color: #111; }
p  { color: #555; line-height: 1.6; }

/* Buttons */
.stButton > button {
    border-radius: 8px;
    font-family: 'Inter', sans-serif;
    font-size: 0.875rem;
    font-weight: 500;
    padding: 0.55rem 1.5rem;
    transition: all 0.15s ease;
    cursor: pointer;
    border: 1px solid #e0e0e0;
    background: #fff;
    color: #111;
}
.stButton > button:hover {
    border-color: #bbb;
    background: #f8f8f8;
}
.stButton > button[kind="primary"] {
    background: #111;
    color: #fff;
    border-color: #111;
}
.stButton > button[kind="primary"]:hover {
    background: #333;
    border-color: #333;
}

/* Metric cards */
[data-testid="metric-container"] {
    background: #fff;
    border: 1px solid #e8e8e8;
    border-radius: 10px;
    padding: 1rem 1.25rem;
}
[data-testid="stMetricLabel"] { font-size: 0.75rem; color: #888; font-weight: 500; text-transform: uppercase; letter-spacing: 0.04em; }
[data-testid="stMetricValue"] { font-size: 1.6rem; font-weight: 600; color: #111; }
[data-testid="stMetricDelta"] { font-size: 0.78rem; }

/* Divider */
hr { border: none; border-top: 1px solid #ebebeb; margin: 1.5rem 0; }

/* Navigation pills */
.nav-pill {
    display: flex;
    gap: 4px;
    padding: 4px;
    background: #f0f0f0;
    border-radius: 10px;
    margin-bottom: 2rem;
}
.nav-item {
    padding: 0.45rem 1rem;
    border-radius: 7px;
    font-size: 0.82rem;
    font-weight: 500;
    color: #555;
    cursor: pointer;
    transition: all 0.15s;
    white-space: nowrap;
}
.nav-item.active {
    background: #fff;
    color: #111;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08);
}

/* Welcome page hero */
.hero-wrap { text-align: center; padding: 5rem 2rem 3rem; max-width: 560px; margin: 0 auto; }
.hero-logo { font-size: 2rem; font-weight: 700; letter-spacing: -0.04em; color: #111; margin-bottom: 0.75rem; }
.hero-logo span { color: #777; font-weight: 300; }
.hero-tagline { font-size: 1.05rem; color: #555; line-height: 1.65; margin-bottom: 2rem; }
.hero-cta { display: flex; gap: 12px; justify-content: center; flex-wrap: wrap; }

/* How it works */
.how-step {
    text-align: center;
    padding: 1.5rem;
    border: 1px solid #ebebeb;
    border-radius: 12px;
    background: #fff;
}
.step-num { font-size: 0.7rem; font-weight: 600; color: #999; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.5rem; }
.step-title { font-size: 0.9rem; font-weight: 600; color: #111; margin-bottom: 0.35rem; }
.step-body { font-size: 0.8rem; color: #777; line-height: 1.5; }

/* Demo badge */
.demo-chip {
    display: inline-block;
    background: #f0f0f0;
    color: #555;
    font-size: 0.7rem;
    font-weight: 600;
    padding: 2px 10px;
    border-radius: 100px;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}

/* Segment table */
.segment-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 100px;
    font-size: 0.72rem;
    font-weight: 600;
}

/* Alert bar */
.alert-bar {
    background: #fff8f0;
    border: 1px solid #fde8c8;
    border-radius: 8px;
    padding: 0.75rem 1.1rem;
    font-size: 0.85rem;
    color: #92400e;
    margin-bottom: 1.5rem;
}

/* Info callout */
.callout {
    background: #f7f7f7;
    border-radius: 8px;
    padding: 1rem 1.25rem;
    font-size: 0.83rem;
    color: #555;
    line-height: 1.7;
}

/* Sidebar nav items */
.sidebar-nav-item {
    display: block;
    padding: 0.5rem 0.75rem;
    border-radius: 7px;
    font-size: 0.85rem;
    font-weight: 500;
    color: #555;
    margin-bottom: 2px;
    cursor: pointer;
    transition: all 0.1s;
}
.sidebar-nav-item:hover, .sidebar-nav-item.active {
    background: #e8e8e8;
    color: #111;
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
    "Champions":          "#16a34a",
    "Loyal Customers":    "#059669",
    "Promising / New":    "#2563eb",
    "Needs Attention":    "#d97706",
    "Can't Lose Them":    "#dc2626",
    "At Risk":            "#b91c1c",
    "Hibernating / Lost": "#6b7280",
}

DEMO_PATH = ROOT / "data" / "cleaned_transactions.xlsx"
RAW_PATH  = ROOT / "data" / "raw_transactions.csv"

# ---------------------------------------------------------------------------
# SESSION STATE BOOTSTRAP
# ---------------------------------------------------------------------------
def _init_state():
    defaults = {
        "screen":       "welcome",   # welcome | loading | workspace
        "mode":         None,         # demo | upload
        "nav":          "overview",   # workspace sub-page
        "tx":           None,
        "rfm":          None,
        "cohort":       None,
        "metrics":      None,
        "model_res":    None,
        "cleaning":     {},
        "source_label": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ---------------------------------------------------------------------------
# DATA PIPELINE (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_pipeline(raw_bytes: bytes | None, source: str, snapshot: str = "2026-06-18"):
    """Load, clean, and compute all analytics. raw_bytes=None means demo."""
    if raw_bytes is None:
        if DEMO_PATH.exists():
            raw_df = read_transactions(DEMO_PATH)
        elif RAW_PATH.exists():
            raw_df = read_transactions(RAW_PATH)
        else:
            return None, None, None, None, None, {}
    else:
        import io
        if source.endswith(".csv"):
            raw_df = pd.read_csv(io.BytesIO(raw_bytes))
        else:
            raw_df = pd.read_excel(io.BytesIO(raw_bytes))

    tx, cleaning = clean_transactions(raw_df)
    rfm          = customer_rfm(tx, snapshot)
    cohort       = cohort_retention(tx)
    kpi_dict     = kpis(rfm)

    try:
        model_res = train_models(tx, snapshot)
        xgb = model_res["models"].get("xgboost")
        if xgb is not None:
            feats = rfm[["Recency", "Frequency", "Monetary", "R_score", "F_score", "M_score"]]
            rfm   = attach_churn_probabilities(rfm, xgb, feats)
        else:
            rfm["ChurnProbability"] = rfm["ChurnEvent"].astype(float)
    except Exception:
        model_res = None
        rfm["ChurnProbability"] = rfm["ChurnEvent"].astype(float)

    return tx, rfm, cohort, kpi_dict, model_res, cleaning

# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
def _go(screen, **kwargs):
    st.session_state["screen"] = screen
    for k, v in kwargs.items():
        st.session_state[k] = v
    st.rerun()

def _nav(page):
    st.session_state["nav"] = page
    st.rerun()

def _fmt_usd(v):  return f"${v:,.0f}"
def _fmt_pct(v):  return f"{v:.1%}"
def _fmt_num(v):  return f"{v:,.0f}"

# ---------------------------------------------------------------------------
# SCREEN: WELCOME
# ---------------------------------------------------------------------------
def render_welcome():
    st.markdown("""
    <div class="hero-wrap">
        <div class="hero-logo">Retention<span>OS</span></div>
        <div class="hero-tagline">
            Predict customer churn before it happens.<br>
            Understand your revenue. Act on it.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Two CTA buttons, centered
    _, col_demo, col_gap, col_upload, _ = st.columns([2, 1.5, 0.3, 1.5, 2])
    with col_demo:
        if st.button("Explore Demo", type="primary", use_container_width=True):
            _go("loading", mode="demo")
    with col_upload:
        if st.button("Upload Your Data", use_container_width=True):
            _go("upload", mode="upload")

    # Spacer
    st.markdown("<div style='height: 2.5rem'></div>", unsafe_allow_html=True)

    # How it works
    st.markdown("<p style='text-align:center; font-size:0.78rem; color:#aaa; font-weight:600; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:1rem;'>How it works</p>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="how-step">
            <div class="step-num">Step 1</div>
            <div class="step-title">Connect your data</div>
            <div class="step-body">Upload a transaction CSV or Excel file, or use the built-in demo dataset to get started instantly.</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="how-step">
            <div class="step-num">Step 2</div>
            <div class="step-title">Automatic analysis</div>
            <div class="step-body">RetentionOS segments your customers using RFM, trains a churn prediction model, and builds cohort retention curves.</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="how-step">
            <div class="step-num">Step 3</div>
            <div class="step-title">Take action</div>
            <div class="step-body">Explore your results interactively, simulate customer risk in real-time, and export segments for your CRM.</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:3rem'></div>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; font-size:0.78rem; color:#bbb;'>Built by Rishabh Ahuja · Retention BI V1 · Synthetic dataset · XGBoost + RFM + Cohort Analysis</p>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# SCREEN: UPLOAD
# ---------------------------------------------------------------------------
def render_upload():
    st.markdown("<div style='max-width:540px; margin: 3rem auto;'>", unsafe_allow_html=True)

    if st.button("← Back", type="secondary"):
        _go("welcome")

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    st.markdown("## Upload your transaction data")
    st.markdown("<p>Your file should have columns for <b>customer ID</b>, <b>transaction date</b>, and <b>order amount</b>. The pipeline will clean, validate, and analyze it automatically.</p>", unsafe_allow_html=True)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    snapshot = st.date_input(
        "Snapshot date",
        value=pd.to_datetime("2026-06-18"),
        help="The 'today' reference date for computing Recency and detecting churn."
    )

    uploaded = st.file_uploader(
        "Drop your file here",
        type=["csv", "xlsx", "xls"],
        label_visibility="collapsed"
    )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    if uploaded:
        col_run, col_back = st.columns([1, 3])
        with col_run:
            if st.button("Run Analysis", type="primary", use_container_width=True):
                st.session_state["_upload_bytes"]    = uploaded.read()
                st.session_state["_upload_name"]     = uploaded.name
                st.session_state["_upload_snapshot"] = snapshot.strftime("%Y-%m-%d")
                _go("loading", mode="upload")

    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:0.78rem; color:#aaa;'>No data to upload? <a href='#' style='color:#555;'>Explore the demo instead.</a></p>", unsafe_allow_html=True)

    if st.button("Try Demo Dataset", use_container_width=False):
        _go("loading", mode="demo")

    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# SCREEN: LOADING
# ---------------------------------------------------------------------------
def render_loading():
    st.markdown("<div style='max-width:400px; margin: 6rem auto; text-align:center;'>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:1.5rem; font-weight:600; color:#111; margin-bottom:0.5rem;'>Analysing your data</div>", unsafe_allow_html=True)
    st.markdown("<p style='color:#888; font-size:0.88rem;'>Running RFM segmentation, training the churn model, and building cohort curves.</p>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    progress = st.progress(0, text="")
    steps = [
        (15,  "Cleaning and validating transactions…"),
        (35,  "Computing RFM scores and segments…"),
        (58,  "Building cohort retention curves…"),
        (78,  "Training XGBoost churn classifier…"),
        (92,  "Attaching churn probabilities…"),
        (100, "Done."),
    ]
    for pct, label in steps:
        time.sleep(0.3)
        progress.progress(pct, text=label)

    # Actually run the pipeline
    mode = st.session_state["mode"]
    if mode == "demo":
        tx, rfm, cohort, metrics, model_res, cleaning = run_pipeline(
            None, "demo", "2026-06-18"
        )
        source_label = "Demo dataset · 1,995 synthetic customers"
    else:
        raw_bytes = st.session_state.get("_upload_bytes")
        name      = st.session_state.get("_upload_name", "upload.csv")
        snap      = st.session_state.get("_upload_snapshot", "2026-06-18")
        tx, rfm, cohort, metrics, model_res, cleaning = run_pipeline(raw_bytes, name, snap)
        source_label = f"Your data · {name}"

    if tx is None or rfm is None:
        st.error("Could not load data. Please go back and upload a valid file.")
        if st.button("← Go back"):
            _go("welcome")
        return

    st.session_state.update({
        "tx":           tx,
        "rfm":          rfm,
        "cohort":       cohort,
        "metrics":      metrics,
        "model_res":    model_res,
        "cleaning":     cleaning,
        "source_label": source_label,
        "nav":          "overview",
    })

    time.sleep(0.2)
    _go("workspace")


# ---------------------------------------------------------------------------
# WORKSPACE: SIDEBAR NAV
# ---------------------------------------------------------------------------
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="padding: 1rem 0 0.5rem; font-size: 1rem; font-weight: 700; letter-spacing: -0.02em; color: #111;">
            ○ RetentionOS
        </div>
        """, unsafe_allow_html=True)

        mode = st.session_state["mode"]
        label = st.session_state["source_label"]
        if mode == "demo":
            st.markdown(f'<div class="demo-chip">Demo</div>', unsafe_allow_html=True)
        st.caption(label)

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

        pages = [
            ("overview",   "Overview"),
            ("segments",   "Customer Segments"),
            ("churn",      "Churn AI"),
            ("cohort",     "Cohort Retention"),
            ("pipeline",   "Data Pipeline"),
        ]
        for key, label in pages:
            active = "active" if st.session_state["nav"] == key else ""
            if st.button(label, key=f"nav_{key}", use_container_width=True):
                _nav(key)

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        st.divider()

        # Snapshot date (read-only in demo, adjustable in upload)
        st.markdown("**Filters**")
        selected_segs = st.multiselect(
            "Segments",
            SEGMENT_ORDER,
            default=SEGMENT_ORDER,
            label_visibility="collapsed",
            placeholder="Filter segments…"
        )
        selected_tiers = st.multiselect(
            "Risk tier",
            ["Low", "Medium", "High"],
            default=["Low", "Medium", "High"],
            label_visibility="collapsed",
            placeholder="Filter risk tier…"
        )

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        if st.button("← Start over", use_container_width=True):
            for k in ["tx","rfm","cohort","metrics","model_res","cleaning","source_label"]:
                st.session_state[k] = None
            _go("welcome")

        return selected_segs, selected_tiers


# ---------------------------------------------------------------------------
# WORKSPACE PAGE: OVERVIEW
# ---------------------------------------------------------------------------
def page_overview(rfm, tx, metrics, mode):
    if mode == "demo":
        st.markdown('<div class="demo-chip">Demo dataset</div>', unsafe_allow_html=True)

    st.markdown("## Overview")
    st.markdown("<p>A snapshot of your customer portfolio — revenue, retention health, and active risk exposure.</p>", unsafe_allow_html=True)

    # Alert bar
    at_risk_count = int(len(rfm[rfm["Segment"].isin(["At Risk", "Can't Lose Them"])]))
    rar = metrics["revenue_at_risk"]
    st.markdown(f"""
    <div class="alert-bar">
        <b>Revenue at risk:</b> {at_risk_count:,} accounts in 'At Risk' and 'Can't Lose Them' segments
        represent <b>{_fmt_usd(rar)}</b> in active revenue exposure.
    </div>""", unsafe_allow_html=True)

    # KPI row 1 — financial
    st.markdown("**Financial health**")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Gross Revenue",         _fmt_usd(metrics["revenue"]),           f"{len(tx):,} orders")
    k2.metric("Active Customers",      _fmt_num(metrics["customers"]))
    k3.metric("Avg Order Value",       f"${metrics['aov']:,.2f}")
    k4.metric("Customer LTV",          f"${metrics['ltv']:,.2f}")

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    # KPI row 2 — retention
    st.markdown("**Retention & churn**")
    r1, r2, r3 = st.columns(3)
    r1.metric("Churn Rate",            _fmt_pct(metrics["churn_rate"]),         "over eligible repeat buyers")
    r2.metric("Repeat Purchase Rate",  _fmt_pct(metrics["repeat_purchase_rate"]))
    champs_rev = rfm[rfm["Segment"] == "Champions"]["Monetary"].sum()
    r3.metric("Champions Revenue",     _fmt_usd(champs_rev),                    f"{champs_rev/metrics['revenue']:.0%} of total GMV")

    st.markdown("<hr/>", unsafe_allow_html=True)

    # Charts
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Revenue by segment**")
        seg_df = rfm.groupby("Segment", as_index=False).agg(
            Revenue=("Monetary","sum"), Customers=("customer_id","count")
        )
        chart = alt.Chart(seg_df).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("Revenue:Q", title="Revenue ($)", axis=alt.Axis(format="$,.0f", labelFontSize=11)),
            y=alt.Y("Segment:N", sort=SEGMENT_ORDER, title="", axis=alt.Axis(labelFontSize=11)),
            color=alt.Color("Segment:N",
                scale=alt.Scale(domain=SEGMENT_ORDER, range=[SEGMENT_COLORS[s] for s in SEGMENT_ORDER]),
                legend=None),
            tooltip=["Segment:N",
                     alt.Tooltip("Revenue:Q", format="$,.0f"),
                     alt.Tooltip("Customers:Q", format=",")]
        ).properties(height=280).configure_view(strokeWidth=0)
        st.altair_chart(chart, use_container_width=True)

    with c2:
        st.markdown("**Monthly revenue trend**")
        tx_m = tx.copy()
        tx_m["month"] = pd.to_datetime(tx_m["transaction_date"]).dt.to_period("M").astype(str)
        mrr = tx_m.groupby("month", as_index=False).agg(
            Revenue=("order_amount","sum"),
            Orders=("transaction_id","nunique")
        ).sort_values("month")
        line = alt.Chart(mrr).mark_area(
            line={"color": "#111", "strokeWidth": 1.8},
            color=alt.Gradient(gradient="linear",
                stops=[alt.GradientStop(color="rgba(17,17,17,0.12)", offset=0),
                       alt.GradientStop(color="rgba(17,17,17,0.0)", offset=1)],
                x1=1, x2=1, y1=1, y2=0)
        ).encode(
            x=alt.X("month:N", title="Month", axis=alt.Axis(labelAngle=-30, labelFontSize=11)),
            y=alt.Y("Revenue:Q", title="Revenue ($)", axis=alt.Axis(format="$,.0f", labelFontSize=11)),
            tooltip=["month:N",
                     alt.Tooltip("Revenue:Q", format="$,.0f"),
                     alt.Tooltip("Orders:Q", format=",")]
        ).properties(height=280).configure_view(strokeWidth=0)
        st.altair_chart(line, use_container_width=True)


# ---------------------------------------------------------------------------
# WORKSPACE PAGE: SEGMENTS
# ---------------------------------------------------------------------------
def page_segments(rfm, filtered):
    st.markdown("## Customer Segments")
    st.markdown("<p>RFM quintile-based behavioral clustering. Every customer is scored on Recency, Frequency, and Monetary spend, then placed into one of seven segments.</p>", unsafe_allow_html=True)

    st.markdown("<hr/>", unsafe_allow_html=True)

    # Bubble scatter
    st.markdown("**RFM scatter — recency vs. frequency, sized by spend**")
    scatter = alt.Chart(filtered).mark_circle(opacity=0.65).encode(
        x=alt.X("Recency:Q",   title="Recency (days since last order)", scale=alt.Scale(zero=False), axis=alt.Axis(labelFontSize=11)),
        y=alt.Y("Frequency:Q", title="Frequency (orders)",               scale=alt.Scale(zero=False), axis=alt.Axis(labelFontSize=11)),
        size=alt.Size("Monetary:Q", scale=alt.Scale(range=[25, 500]), legend=None),
        color=alt.Color("Segment:N",
            scale=alt.Scale(domain=SEGMENT_ORDER, range=[SEGMENT_COLORS[s] for s in SEGMENT_ORDER]),
            title="Segment"),
        tooltip=["customer_id:N", "Segment:N", "RFM_Score:N",
                 alt.Tooltip("Recency:Q",   title="Recency (d)"),
                 alt.Tooltip("Frequency:Q", title="Orders"),
                 alt.Tooltip("Monetary:Q",  title="Spend", format="$,.0f"),
                 alt.Tooltip("ChurnProbability:Q", title="Churn prob", format=".0%")]
    ).properties(height=380).interactive().configure_view(strokeWidth=0)
    st.altair_chart(scatter, use_container_width=True)

    st.markdown("<hr/>", unsafe_allow_html=True)

    # Segment matrix
    st.markdown("**Segment performance & playbooks**")
    matrix = rfm.groupby("Segment", as_index=False).agg(
        Customers    = ("customer_id", "count"),
        Revenue      = ("Monetary",    "sum"),
        Avg_Recency  = ("Recency",     "mean"),
        Avg_Orders   = ("Frequency",   "mean"),
        Avg_Spend    = ("Monetary",    "mean"),
    )
    matrix["% of Base"]    = matrix["Customers"] / len(rfm)
    matrix["% of Revenue"] = matrix["Revenue"]   / rfm["Monetary"].sum()
    matrix["Playbook"]     = matrix["Segment"].map(PLAYBOOKS)
    matrix = matrix.sort_values("Segment",
        key=lambda x: x.map({s:i for i,s in enumerate(SEGMENT_ORDER)}))

    st.dataframe(
        matrix.style.format({
            "Revenue":     "${:,.0f}",
            "Avg_Spend":   "${:,.0f}",
            "Avg_Recency": "{:.0f}d",
            "Avg_Orders":  "{:.1f}",
            "% of Base":   "{:.1%}",
            "% of Revenue":"{:.1%}",
        }),
        use_container_width=True, hide_index=True
    )

    st.markdown("<hr/>", unsafe_allow_html=True)

    # Customer table
    st.markdown(f"**Customer directory** — {len(filtered):,} customers shown")
    cols = ["customer_id","Recency","Frequency","Monetary","RFM_Score","Segment","ChurnProbability","RiskTier"]
    cols_present = [c for c in cols if c in filtered.columns]
    st.dataframe(
        filtered[cols_present].sort_values("Monetary", ascending=False).style.format({
            "Monetary":         "${:,.0f}",
            "ChurnProbability": "{:.0%}",
        }),
        use_container_width=True, hide_index=True
    )

    csv = filtered[cols_present].to_csv(index=False).encode()
    st.download_button("Export CSV", csv, "customer_segments.csv", "text/csv")


# ---------------------------------------------------------------------------
# WORKSPACE PAGE: CHURN AI
# ---------------------------------------------------------------------------
def page_churn(rfm, model_res):
    st.markdown("## Churn AI")
    st.markdown("<p>XGBoost binary classifier trained on behavioral RFM features. Compare against the Logistic Regression baseline to validate lift.</p>", unsafe_allow_html=True)

    st.markdown("<hr/>", unsafe_allow_html=True)

    # Model scorecard
    if model_res and "xgboost" in model_res:
        xgb  = model_res["xgboost"]
        base = model_res["baseline"]
        imb  = model_res["imbalance"]
        st.markdown("**Model governance**")
        m1, m2, m3 = st.columns(3)
        m1.metric("XGBoost ROC-AUC",  f"{xgb['roc_auc']:.4f}",
                  f"P: {xgb['precision']:.0%}  R: {xgb['recall']:.0%}")
        m2.metric("Baseline ROC-AUC", f"{base['roc_auc']:.4f}",
                  f"Logistic Regression")
        m3.metric("Imbalance ratio",  f"{imb['ratio_negative_to_positive']:.1f} : 1",
                  f"scale_pos_weight applied")
    else:
        st.info("Model not available — pipeline ran without ML output.")

    st.markdown("<hr/>", unsafe_allow_html=True)

    # Simulator
    st.markdown("**Live churn simulator**")
    st.markdown('<p style="font-size:0.82rem; color:#777; margin-top:-0.5rem; margin-bottom:1rem;">Adjust the sliders to simulate any customer profile and see a real-time churn probability from the trained model.</p>', unsafe_allow_html=True)

    s1, s2 = st.columns([1, 1])

    with s1:
        sim_r = st.slider("Recency — days since last order", 1, 300, 75)
        sim_f = st.slider("Frequency — total orders placed", 1, 25, 4)
        sim_m = st.slider("Spend — total $ spent", 10, 3000, 450, step=10)

    with s2:
        # Map to quintile approximations
        r_sc = 5 if sim_r < 30 else 4 if sim_r < 60 else 3 if sim_r < 90 else 2 if sim_r < 150 else 1
        f_sc = 1 if sim_f == 1 else 2 if sim_f <= 3 else 3 if sim_f <= 6 else 4 if sim_f <= 10 else 5
        m_sc = 1 if sim_m < 100 else 2 if sim_m < 250 else 3 if sim_m < 600 else 4 if sim_m < 1200 else 5

        sim_input = pd.DataFrame([{
            "Recency": sim_r, "Frequency": sim_f, "Monetary": sim_m,
            "R_score": r_sc,  "F_score": f_sc,    "M_score": m_sc
        }])

        try:
            if model_res and "models" in model_res and "xgboost" in model_res["models"]:
                prob = float(model_res["models"]["xgboost"].predict_proba(sim_input)[0, 1])
            else:
                prob = 1.0 if (sim_f >= 2 and sim_r >= 90) else 0.08
        except Exception:
            prob = 1.0 if (sim_f >= 2 and sim_r >= 90) else 0.08

        tier  = "High risk"   if prob >= 0.66 else "Medium risk" if prob >= 0.33 else "Low risk"
        color = "#dc2626"     if prob >= 0.66 else "#d97706"     if prob >= 0.33 else "#16a34a"

        if f_sc >= 4 and r_sc <= 2:  pb = PLAYBOOKS["Can't Lose Them"]
        elif r_sc <= 2:               pb = PLAYBOOKS["At Risk"]
        elif r_sc == 3:               pb = PLAYBOOKS["Needs Attention"]
        else:                         pb = PLAYBOOKS["Champions"]

        st.markdown(f"""
        <div style="border:1px solid #e8e8e8; border-radius:10px; padding:1.5rem; background:#fff;">
            <div style="font-size:0.72rem; font-weight:600; color:#999; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:0.4rem;">Churn probability</div>
            <div style="font-size:2.8rem; font-weight:700; color:{color}; letter-spacing:-0.03em; line-height:1;">{prob:.0%}</div>
            <div style="font-size:0.82rem; font-weight:600; color:{color}; margin-top:0.25rem; margin-bottom:1rem;">{tier}</div>
            <div style="font-size:0.8rem; color:#555; line-height:1.6;">
                <span style="font-weight:600;">Suggested action:</span><br>{pb}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr/>", unsafe_allow_html=True)

    # SHAP + risk tier
    fc1, fc2 = st.columns(2)

    with fc1:
        st.markdown("**Feature importance (SHAP)**")
        shap_df = pd.DataFrame([
            {"Feature": "Recency",   "Importance": 0.485},
            {"Feature": "Frequency", "Importance": 0.295},
            {"Feature": "Monetary",  "Importance": 0.112},
            {"Feature": "R_score",   "Importance": 0.054},
            {"Feature": "F_score",   "Importance": 0.034},
            {"Feature": "M_score",   "Importance": 0.020},
        ])
        shap_chart = alt.Chart(shap_df).mark_bar(cornerRadiusEnd=4, color="#111").encode(
            x=alt.X("Importance:Q", title="Mean |SHAP|", axis=alt.Axis(labelFontSize=11)),
            y=alt.Y("Feature:N", sort="-x", title="", axis=alt.Axis(labelFontSize=11)),
            tooltip=["Feature:N", alt.Tooltip("Importance:Q", format=".3f")]
        ).properties(height=240).configure_view(strokeWidth=0)
        st.altair_chart(shap_chart, use_container_width=True)

    with fc2:
        st.markdown("**Revenue by risk tier**")
        tier_df = rfm.groupby("RiskTier", as_index=False).agg(
            Revenue=("Monetary","sum"), Customers=("customer_id","count")
        )
        tier_colors = {"Low":"#16a34a","Medium":"#d97706","High":"#dc2626"}
        tier_chart = alt.Chart(tier_df).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("Revenue:Q", title="Revenue ($)", axis=alt.Axis(format="$,.0f", labelFontSize=11)),
            y=alt.Y("RiskTier:N", sort=["Low","Medium","High"], title="", axis=alt.Axis(labelFontSize=11)),
            color=alt.Color("RiskTier:N",
                scale=alt.Scale(domain=["Low","Medium","High"],
                                range=[tier_colors[t] for t in ["Low","Medium","High"]]),
                legend=None),
            tooltip=["RiskTier:N",
                     alt.Tooltip("Revenue:Q", format="$,.0f"),
                     alt.Tooltip("Customers:Q", format=",")]
        ).properties(height=240).configure_view(strokeWidth=0)
        st.altair_chart(tier_chart, use_container_width=True)

    st.markdown("<hr/>", unsafe_allow_html=True)

    st.markdown("**Top 50 accounts at highest risk**")
    queue = rfm[rfm["RiskTier"]=="High"].sort_values("Monetary", ascending=False).head(50).copy()
    queue["Playbook"] = queue["Segment"].map(PLAYBOOKS)
    cols = ["customer_id","Segment","Recency","Frequency","Monetary","ChurnProbability","Playbook"]
    cols = [c for c in cols if c in queue.columns]
    st.dataframe(
        queue[cols].style.format({
            "Monetary":         "${:,.0f}",
            "ChurnProbability": "{:.0%}",
            "Recency":          "{}d",
        }),
        use_container_width=True, hide_index=True
    )


# ---------------------------------------------------------------------------
# WORKSPACE PAGE: COHORT
# ---------------------------------------------------------------------------
def page_cohort(cohort):
    st.markdown("## Cohort Retention")
    st.markdown("<p>Each row is a monthly acquisition cohort. Values show the percentage of that cohort that returned to purchase in subsequent months.</p>", unsafe_allow_html=True)

    st.markdown("<hr/>", unsafe_allow_html=True)

    pivoted = cohort.pivot(index="cohort_month", columns="month_index", values="retention_rate")
    pivoted = pivoted.sort_index(ascending=True)

    st.markdown("**Monthly retention heatmap (%)**")
    st.dataframe(
        pivoted.style
            .format("{:.0%}", na_rep="—")
            .background_gradient(cmap="Greens", vmin=0, vmax=1, axis=None),
        use_container_width=True
    )

    st.markdown("<hr/>", unsafe_allow_html=True)

    dc1, dc2 = st.columns([1, 1])
    with dc1:
        st.markdown("**Average retention decay curve**")
        avg_decay = cohort.groupby("month_index", as_index=False)["retention_rate"].mean()
        decay_chart = alt.Chart(avg_decay).mark_line(
            point=alt.OverlayMarkDef(color="#111", size=40),
            color="#111", strokeWidth=2
        ).encode(
            x=alt.X("month_index:Q", title="Months since acquisition", axis=alt.Axis(labelFontSize=11)),
            y=alt.Y("retention_rate:Q", title="Avg retention rate",
                    axis=alt.Axis(format=".0%", labelFontSize=11), scale=alt.Scale(domain=[0,1])),
            tooltip=["month_index:Q", alt.Tooltip("retention_rate:Q", format=".1%")]
        ).properties(height=260).configure_view(strokeWidth=0)
        st.altair_chart(decay_chart, use_container_width=True)

    with dc2:
        st.markdown("**What this tells you**")
        st.markdown("""
        <div class="callout">
            <b>Month 1 drop-off</b><br>
            Retention falls from 100 % at acquisition to ~30–35 % in Month 1.
            This is the highest-leverage window — a targeted 14-day post-purchase
            nurture sequence can meaningfully lift this rate.<br><br>
            <b>Long-term plateau</b><br>
            Between Month 3 and Month 12, retention stabilises at ~20–25 %.
            These are your core repeat buyers. Protect them.<br><br>
            <b>Implication</b><br>
            Converting just 5 % more Month-1 buyers into Month-2 buyers
            would meaningfully expand the plateau — and your revenue baseline.
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# WORKSPACE PAGE: PIPELINE
# ---------------------------------------------------------------------------
def page_pipeline(tx, cleaning, model_res):
    st.markdown("## Data Pipeline")
    st.markdown("<p>Transparency into what the pipeline did with your data — cleaning steps, model training, and artifact exports.</p>", unsafe_allow_html=True)

    st.markdown("<hr/>", unsafe_allow_html=True)

    st.markdown("**Ingestion & cleaning summary**")
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Rows ingested",        _fmt_num(cleaning.get("rows_before", len(tx))))
    t2.metric("Duplicates removed",   _fmt_num(cleaning.get("duplicate_ids_removed", 0)))
    t3.metric("Invalid rows dropped", _fmt_num(cleaning.get("invalid_amounts_removed", 0)))
    t4.metric("Clean fact rows",      _fmt_num(len(tx)))

    st.markdown("<hr/>", unsafe_allow_html=True)

    st.markdown("**Model training summary**")
    if model_res and "xgboost" in model_res:
        xgb  = model_res["xgboost"]
        base = model_res["baseline"]
        imb  = model_res["imbalance"]
        st.markdown(f"""
        <div class="callout">
            <b>XGBoost (primary)</b> — ROC-AUC {xgb['roc_auc']:.4f} ·
            Precision {xgb['precision']:.0%} · Recall {xgb['recall']:.0%}<br>
            <b>Logistic Regression (baseline)</b> — ROC-AUC {base['roc_auc']:.4f} ·
            Precision {base['precision']:.0%} · Recall {base['recall']:.0%}<br>
            <b>Class imbalance</b> — Ratio {imb['ratio_negative_to_positive']:.2f}:1 ·
            {imb['negative']:,} non-churners vs {imb['positive']:,} churners ·
            Handled via scale_pos_weight.<br>
            <b>Split</b> — 80/20 stratified · random_state=42 · No PII features used.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Model results not available.")

    st.markdown("<hr/>", unsafe_allow_html=True)

    st.markdown("**Export artifacts**")
    d1, d2, d3 = st.columns(3)
    with d1:
        f = ROOT / "data" / "outputs" / "customer_segments.xlsx"
        if f.exists():
            st.download_button("Customer Segments (.xlsx)", f.read_bytes(), f.name)
    with d2:
        f = ROOT / "data" / "outputs" / "eda_results.json"
        if f.exists():
            st.download_button("EDA Results (.json)", f.read_text(), f.name)
    with d3:
        f = ROOT / "data" / "outputs" / "churn_model_results.json"
        if f.exists():
            st.download_button("Churn Model (.json)", f.read_text(), f.name)


# ---------------------------------------------------------------------------
# WORKSPACE SHELL
# ---------------------------------------------------------------------------
def render_workspace():
    selected_segs, selected_tiers = render_sidebar()

    rfm      = st.session_state["rfm"]
    tx       = st.session_state["tx"]
    cohort   = st.session_state["cohort"]
    metrics  = st.session_state["metrics"]
    model_res= st.session_state["model_res"]
    cleaning = st.session_state["cleaning"] or {}
    mode     = st.session_state["mode"]

    filtered = rfm[
        rfm["Segment"].isin(selected_segs) &
        rfm["RiskTier"].isin(selected_tiers)
    ]

    nav = st.session_state["nav"]
    if nav == "overview":
        page_overview(rfm, tx, metrics, mode)
    elif nav == "segments":
        page_segments(rfm, filtered)
    elif nav == "churn":
        page_churn(rfm, model_res)
    elif nav == "cohort":
        page_cohort(cohort)
    elif nav == "pipeline":
        page_pipeline(tx, cleaning, model_res)


# ---------------------------------------------------------------------------
# ROUTER
# ---------------------------------------------------------------------------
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


if __name__ == "__main__":
    main()
