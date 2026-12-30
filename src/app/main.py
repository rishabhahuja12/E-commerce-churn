#!/usr/bin/env python
"""
RetentionOS — Editorial Retention Intelligence & Churn Ledger (V1.1).

Design direction: warm archival broadsheet + precision financial ledger
(Instrument Serif + Plus Jakarta Sans + JetBrains Mono).

Entry paths:
  - Explore Demo (seed-42 synthetic data; local workbook or in-memory generation)
  - Connect PostgreSQL (shown automatically when DATABASE_URL or DB_* env vars are set)
  - Upload Ledger (CSV/XLSX matching the canonical 6-column transaction schema)
"""
from __future__ import annotations

import io
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
from matplotlib.colors import LinearSegmentedColormap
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
    MIN_ELIGIBLE_FREQUENCY,
    attach_churn_probabilities,
    build_feature_matrix,
    shap_explanations,
    train_models,
)
from src.pipeline.data_quality import TRANSACTION_COLUMNS, clean_transactions, read_transactions
from src.pipeline.eda_analysis import run_eda_on_frame
from src.pipeline.logging_config import get_logger, log_duration
from src.pipeline.rfm_analysis import (
    DEFAULT_SNAPSHOT,
    SEGMENT_ORDER,
    classify_risk_tier,
    cohort_retention,
    customer_rfm,
    kpis,
)

LOGGER = get_logger("retention.app")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety cap
MAX_UPLOAD_ROWS = 250_000
UPLOAD_COOLDOWN_SECONDS = 3.0

# ---------------------------------------------------------------------------
# PAGE CONFIG & EDITORIAL ALTAIR THEME
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RetentionOS — Retention Ledger",
    page_icon="§",
    layout="wide",
    initial_sidebar_state="auto",
)

BG = "#0B0D14"
SURFACE = "#131722"
BORDER = "rgba(235, 240, 248, 0.08)"
INK = "#F1F3F7"
MUTED = "#A3AEC2"
SUBTLE = "#738099"
ACCENT = "#27CEB7"
POSITIVE = "#2CC98F"
WARNING = "#F5A623"
DANGER = "#E95449"

EDITORIAL_CMAP = LinearSegmentedColormap.from_list(
    "obsidian_teal", ["#131824", "#16333B", "#1A6B69", "#27CEB7"]
)

SEGMENT_COLORS = {
    "Champions":          "#2CC98F",
    "Loyal Customers":    "#27CEB7",
    "Promising / New":    "#5B9CF6",
    "Needs Attention":    "#F5A623",
    "Can't Lose Them":    "#F97316",
    "At Risk":            "#E95449",
    "Hibernating / Lost": "#64748B",
}

RISK_COLORS = {
    "Low":    POSITIVE,
    "Medium": WARNING,
    "High":   DANGER,
}

PLAYBOOKS = {
    "Champions":          "VIP early access, referral credit, review prompt.",
    "Loyal Customers":    "Adjacent-category cross-sell, tiered rewards.",
    "Promising / New":    "14-day onboarding sequence, second-order nudge.",
    "Needs Attention":    "Time-bounded offer, personal check-in email.",
    "Can't Lose Them":    "High-touch win-back call and targeted credit.",
    "At Risk":            "3-step automated win-back + feedback prompt.",
    "Hibernating / Lost": "Quarterly reactivation sweep or suppress paid ads.",
}


def _apply_editorial_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(background="transparent")
        .configure_view(strokeWidth=0, fill="transparent")
        .configure_axis(
            domain=False,
            ticks=False,
            gridColor="rgba(235, 240, 248, 0.06)",
            gridWidth=1,
            labelColor=SUBTLE,
            titleColor=MUTED,
            labelFont="Inter, sans-serif",
            labelFontSize=11,
            titleFont="Inter, sans-serif",
            titleFontSize=11,
            titleFontWeight=500,
            titlePadding=10,
        )
        .configure_legend(
            labelFont="Inter, sans-serif",
            labelFontSize=11,
            labelColor=MUTED,
            titleFont="Outfit, sans-serif",
            titleFontSize=11,
            titleColor=INK,
        )
    )


# ---------------------------------------------------------------------------
# OBSIDIAN GLASS DESIGN SYSTEM (HSL TOKENS + OUTFIT / INTER + GLASSMORPHISM)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Outfit:wght@500;600;700&display=swap');

:root {
    --bg: hsl(228, 24%, 6%);
    --bg-elevated: hsl(226, 24%, 9%);
    --glass: hsla(226, 22%, 11%, 0.72);
    --glass-hover: hsla(226, 22%, 14%, 0.84);
    --border: hsla(220, 24%, 92%, 0.08);
    --border-hover: hsla(172, 68%, 48%, 0.36);
    --border-strong: hsla(220, 24%, 92%, 0.16);
    --ink: hsl(220, 20%, 96%);
    --muted: hsl(220, 14%, 70%);
    --subtle: hsl(220, 11%, 54%);
    --accent: hsl(172, 68%, 48%);
    --accent-soft: hsla(172, 68%, 48%, 0.12);
    --positive: hsl(158, 64%, 48%);
    --positive-soft: hsla(158, 64%, 48%, 0.12);
    --warning: hsl(38, 92%, 58%);
    --warning-soft: hsla(38, 92%, 58%, 0.12);
    --danger: hsl(4, 78%, 60%);
    --danger-soft: hsla(4, 78%, 60%, 0.12);
}

html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--ink);
    background:
        radial-gradient(64rem 34rem at 12% -6%, hsla(172, 68%, 48%, 0.09), transparent 58%),
        radial-gradient(48rem 28rem at 92% 4%, hsla(217, 78%, 58%, 0.08), transparent 56%),
        var(--bg);
    -webkit-font-smoothing: antialiased;
}

#MainMenu, footer { visibility: hidden; }
.stDeployButton { display: none; }
header[data-testid="stHeader"] {
    background: transparent;
    border-bottom: none;
}

section[data-testid="stSidebar"] {
    background: hsla(228, 25%, 7%, 0.88);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.4rem;
}

.block-container {
    padding-top: 1.8rem;
    padding-bottom: 3.5rem;
    max-width: 1260px;
}

h1, h2, h3 {
    font-family: 'Outfit', 'Inter', sans-serif;
    color: var(--ink);
    letter-spacing: -0.025em;
}

/* Buttons with crisp transitions & focus rings */
.stButton > button,
.stDownloadButton > button {
    border-radius: 10px;
    font-family: 'Inter', sans-serif;
    font-size: 0.85rem;
    font-weight: 500;
    padding: 0.56rem 1.05rem;
    border: 1px solid var(--border-strong);
    background: var(--glass);
    backdrop-filter: blur(14px);
    color: var(--ink);
    box-shadow: 0 1px 0 hsla(0, 0%, 100%, 0.04) inset;
    transition: all 0.2s ease-in-out;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: var(--border-hover);
    background: var(--glass-hover);
    color: var(--ink);
    transform: translateY(-1px);
    box-shadow: 0 8px 20px hsla(228, 40%, 2%, 0.42);
}
.stButton > button:focus-visible,
.stDownloadButton > button:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, hsl(172, 68%, 42%) 0%, hsl(186, 72%, 40%) 100%);
    color: hsl(228, 30%, 6%);
    border-color: hsla(172, 72%, 65%, 0.45);
    font-weight: 600;
    box-shadow: 0 8px 22px hsla(172, 68%, 42%, 0.24);
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, hsl(172, 72%, 48%) 0%, hsl(186, 74%, 46%) 100%);
    color: hsl(228, 30%, 5%);
    border-color: hsla(172, 72%, 72%, 0.65);
    transform: translateY(-1px);
    box-shadow: 0 10px 26px hsla(172, 68%, 48%, 0.34);
}

/* Sidebar navigation rail */
section[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start;
    text-align: left;
    border: 1px solid transparent;
    border-radius: 9px;
    background: transparent;
    color: var(--muted);
    padding: 0.5rem 0.75rem;
    font-size: 0.84rem;
    font-weight: 500;
    box-shadow: none;
    backdrop-filter: none;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: hsla(220, 24%, 92%, 0.05);
    border-color: var(--border);
    color: var(--ink);
    transform: none;
    box-shadow: none;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: var(--accent-soft);
    border-color: hsla(172, 68%, 48%, 0.38);
    color: var(--accent);
    font-weight: 600;
    box-shadow: none;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    background: hsla(172, 68%, 48%, 0.18);
    color: hsl(172, 78%, 62%);
    transform: none;
}

hr {
    border: none;
    border-top: 1px solid var(--border);
    margin: 1.5rem 0;
}

/* Topbar / masthead */
.masthead {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.75rem 1.15rem;
    margin-bottom: 3rem;
    background: var(--glass);
    backdrop-filter: blur(18px);
    border: 1px solid var(--border);
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 500;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--muted);
}
.masthead-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 10px var(--accent);
    margin-right: 8px;
    vertical-align: middle;
}

/* Cover hero */
.cover-headline {
    font-family: 'Outfit', 'Inter', sans-serif;
    font-size: clamp(2.6rem, 4.9vw, 4rem);
    font-weight: 700;
    line-height: 1.04;
    letter-spacing: -0.035em;
    color: var(--ink);
    margin: 0 0 1.15rem 0;
}
.cover-headline em {
    font-style: normal;
    background: linear-gradient(120deg, hsl(172, 74%, 56%) 0%, hsl(204, 86%, 66%) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.cover-lead {
    font-size: 1.03rem;
    line-height: 1.65;
    color: var(--muted);
    max-width: 540px;
    margin: 0 0 1.9rem 0;
}

/* Glass spec card */
.spec-panel {
    background: var(--glass);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.35rem 1.45rem;
    box-shadow: 0 16px 40px hsla(228, 45%, 2%, 0.42);
    transition: all 0.2s ease-in-out;
}
.spec-panel:hover {
    border-color: var(--border-hover);
}
.spec-panel-head {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--accent);
    padding-bottom: 0.75rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 0.25rem;
}
.spec-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 1rem;
    padding: 0.7rem 0;
    border-bottom: 1px solid hsla(220, 24%, 92%, 0.05);
    font-size: 0.84rem;
}
.spec-row:last-child { border-bottom: none; padding-bottom: 0.1rem; }
.spec-key { color: var(--subtle); }
.spec-val {
    font-variant-numeric: tabular-nums;
    font-size: 0.81rem;
    font-weight: 600;
    color: var(--ink);
    text-align: right;
}

/* Workflow glass grid */
.wf-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin-top: 3rem;
}
.wf-col {
    background: var(--glass);
    backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.35rem 1.4rem;
    transition: all 0.2s ease-in-out;
}
.wf-col:hover {
    border-color: var(--border-hover);
    transform: translateY(-2px);
    background: var(--glass-hover);
}
.wf-num {
    font-size: 0.69rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    color: var(--accent);
    margin-bottom: 0.5rem;
}
.wf-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.18rem;
    font-weight: 600;
    color: var(--ink);
    margin-bottom: 0.4rem;
}
.wf-body {
    font-size: 0.84rem;
    line-height: 1.58;
    color: var(--muted);
}

/* Workspace page header */
.page-eyebrow {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.3rem;
}
.page-title {
    font-family: 'Outfit', 'Inter', sans-serif;
    font-size: 2.25rem;
    font-weight: 700;
    line-height: 1.08;
    letter-spacing: -0.03em;
    color: var(--ink);
    margin: 0 0 0.42rem 0;
}
.page-insight {
    font-size: 0.94rem;
    line-height: 1.55;
    color: var(--muted);
    max-width: 820px;
    padding-bottom: 1.15rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.35rem;
}

/* Glassmorphic KPI cards */
.kpi-strip {
    display: grid;
    grid-template-columns: repeat(var(--cols, 4), 1fr);
    gap: 0.85rem;
    margin-bottom: 0.9rem;
}
.kpi-cell {
    background: var(--glass);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 1.05rem 1.2rem;
    box-shadow: 0 8px 24px hsla(228, 45%, 2%, 0.28);
    transition: all 0.2s ease-in-out;
}
.kpi-cell:hover {
    border-color: var(--border-hover);
    transform: translateY(-2px);
    background: var(--glass-hover);
}
.kpi-label {
    font-size: 0.69rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--subtle);
    margin-bottom: 0.4rem;
}
.kpi-val {
    font-family: 'Outfit', 'Inter', sans-serif;
    font-size: 1.65rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.025em;
    color: var(--ink);
    line-height: 1.15;
}
.kpi-sub {
    display: inline-block;
    font-size: 0.74rem;
    color: var(--muted);
    margin-top: 0.4rem;
}
.kpi-sub.pos {
    color: var(--positive);
    background: var(--positive-soft);
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 500;
}
.kpi-sub.neg {
    color: var(--danger);
    background: var(--danger-soft);
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 500;
}
.kpi-sub.warn {
    color: var(--warning);
    background: var(--warning-soft);
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 500;
}

/* Section headers */
.sec-head {
    font-family: 'Outfit', 'Inter', sans-serif;
    font-size: 1.02rem;
    font-weight: 600;
    color: var(--ink);
    letter-spacing: -0.015em;
    margin: 0.45rem 0 0.14rem 0;
}
.sec-note {
    font-size: 0.81rem;
    color: var(--subtle);
    margin: 0 0 0.75rem 0;
    line-height: 1.45;
}

/* Sidebar brand & chip */
.rail-brand {
    font-family: 'Outfit', sans-serif;
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--ink);
    margin-bottom: 0.35rem;
}
.rail-brand span { color: var(--accent); }
.rail-chip {
    display: inline-block;
    font-size: 0.66rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 3px 9px;
    border-radius: 999px;
    border: 1px solid var(--border-strong);
    color: var(--muted);
    background: hsla(220, 24%, 92%, 0.04);
    margin: 0.15rem 0 0.35rem 0;
}
.rail-chip.pg {
    border-color: hsla(158, 64%, 48%, 0.4);
    color: var(--positive);
    background: var(--positive-soft);
}
.rail-chip.upload {
    border-color: hsla(38, 92%, 58%, 0.4);
    color: var(--warning);
    background: var(--warning-soft);
}

/* Callouts */
.ledger-notice {
    border: 1px solid hsla(4, 78%, 60%, 0.32);
    border-left: 3px solid var(--danger);
    background: hsla(4, 78%, 60%, 0.08);
    backdrop-filter: blur(12px);
    border-radius: 11px;
    padding: 0.82rem 1.05rem;
    font-size: 0.85rem;
    color: hsl(4, 80%, 84%);
    margin-bottom: 1.25rem;
    line-height: 1.5;
}
.ledger-note {
    border: 1px solid hsla(172, 68%, 48%, 0.28);
    border-left: 3px solid var(--accent);
    background: hsla(172, 68%, 48%, 0.07);
    backdrop-filter: blur(12px);
    border-radius: 11px;
    padding: 0.82rem 1.05rem;
    font-size: 0.84rem;
    color: hsl(172, 36%, 86%);
    margin: 0.75rem 0 1rem;
    line-height: 1.55;
}

/* Temporal window timeline strip */
.window-strip {
    display: grid;
    grid-template-columns: 1.4fr 0.1fr 1fr;
    gap: 0.6rem;
    align-items: center;
    background: var(--glass);
    backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 1.25rem;
}
.win-block-tag {
    font-size: 0.66rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--subtle);
}
.win-block-main {
    font-family: 'Outfit', 'Inter', sans-serif;
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--ink);
    margin-top: 0.18rem;
}
.win-arrow {
    text-align: center;
    color: var(--accent);
    font-size: 1.15rem;
    font-weight: 600;
}

/* Simulator glass panel */
.sim-panel {
    background: var(--glass);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid var(--border-strong);
    border-radius: 14px;
    padding: 1.45rem 1.55rem;
    box-shadow: 0 16px 36px hsla(228, 45%, 2%, 0.42);
    transition: all 0.2s ease-in-out;
}
.sim-panel:hover { border-color: var(--border-hover); }
.sim-prob {
    font-family: 'Outfit', 'Inter', sans-serif;
    font-size: 3.1rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.04em;
    line-height: 1.05;
    margin: 0.28rem 0 0.2rem 0;
}
.sim-bar-track {
    width: 100%;
    height: 7px;
    background: hsla(220, 24%, 92%, 0.08);
    border-radius: 999px;
    overflow: hidden;
    margin: 0.9rem 0 1rem 0;
}
.sim-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.2s ease-in-out;
}
.sim-kv {
    display: flex;
    justify-content: space-between;
    font-size: 0.81rem;
    padding: 0.42rem 0;
    border-bottom: 1px solid hsla(220, 24%, 92%, 0.06);
    color: var(--muted);
}
.sim-kv b {
    color: var(--ink);
    font-variant-numeric: tabular-nums;
}

/* Smooth transitions, skeleton shimmer, empty states & responsive grid */
@keyframes shimmer {
    0%   { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}
@keyframes pageFade {
    from { opacity: 0.92; }
    to   { opacity: 1; }
}
.skeleton-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.85rem;
    margin: 1rem 0 1.25rem;
}
.skeleton-card, .skeleton-chart {
    border-radius: 13px;
    border: 1px solid var(--border);
    background: linear-gradient(
        90deg,
        hsla(226, 22%, 11%, 0.72) 25%,
        hsla(226, 22%, 16%, 0.88) 50%,
        hsla(226, 22%, 11%, 0.72) 75%
    );
    background-size: 200% 100%;
    animation: shimmer 1.4s ease-in-out infinite;
}
.skeleton-card { height: 108px; }
.skeleton-chart { height: 240px; }

.empty-state {
    background: var(--glass);
    backdrop-filter: blur(18px);
    border: 1px dashed var(--border-strong);
    border-radius: 14px;
    padding: 2.2rem 1.8rem;
    text-align: center;
    margin: 1.25rem 0;
}
.empty-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.2rem;
    font-weight: 600;
    color: var(--ink);
    margin-bottom: 0.35rem;
}
.empty-body {
    font-size: 0.88rem;
    color: var(--muted);
    max-width: 480px;
    margin: 0 auto;
    line-height: 1.55;
}

.kpi-cell { min-height: 108px; }
.block-container { animation: pageFade 0.16s ease-out; }

@media (max-width: 1024px) {
    .kpi-strip { grid-template-columns: repeat(2, 1fr); }
    .skeleton-grid { grid-template-columns: repeat(2, 1fr); }
}
@media (max-width: 900px) {
    .wf-grid { grid-template-columns: 1fr; }
    .window-strip { grid-template-columns: 1fr; }
    .win-arrow { display: none; }
}
@media (max-width: 640px) {
    .kpi-strip { grid-template-columns: 1fr; }
    .skeleton-grid { grid-template-columns: 1fr; }
    .masthead { flex-direction: column; gap: 0.35rem; border-radius: 12px; text-align: center; }
    .cover-headline { font-size: 2.2rem; }
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# STATE & DATA SOURCES
# ---------------------------------------------------------------------------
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
    "_upload_bytes": None,
    "_upload_name": None,
    "_upload_snapshot": None,
}

for _k, _v in STATE_DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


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
            feat_df = build_feature_matrix(rfm, tx, snapshot)[FEATURE_COLUMNS]
            rfm = attach_churn_probabilities(rfm, xgb, feat_df)
            try:
                model_res["shap"] = shap_explanations(xgb, feat_df)
            except Exception as exc:
                model_res["shap"] = {"error": str(exc), "global_mean_abs": {}, "local": []}
        else:
            rfm = rfm.copy()
            rfm["ChurnProbability"] = rfm["ChurnEvent"].astype(float)
            rfm["RiskTier"] = rfm["ChurnProbability"].apply(classify_risk_tier)
            rfm["ModelEligible"] = rfm["Frequency"] >= MIN_ELIGIBLE_FREQUENCY
            model_error = "XGBoost is not installed; falling back to snapshot churn rule."
    except Exception as exc:
        model_error = str(exc)
        rfm = rfm.copy()
        rfm["ChurnProbability"] = rfm["ChurnEvent"].astype(float)
        rfm["RiskTier"] = rfm["ChurnProbability"].apply(classify_risk_tier)
        rfm["ModelEligible"] = rfm["Frequency"] >= MIN_ELIGIBLE_FREQUENCY
    return rfm, model_res, model_error


@st.cache_data(show_spinner=False, ttl=300, max_entries=4)
def load_demo_workspace(snapshot: str = "2026-06-18"):
    with log_duration(LOGGER, "app.load_demo", snapshot_date=snapshot):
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


def validate_upload_limits(raw_bytes: bytes, row_count: int | None = None) -> None:
    """Enforce upload byte and row caps to protect single-node app memory."""
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        mb = len(raw_bytes) / (1024 * 1024)
        raise ValueError(f"File too large ({mb:.1f} MB). Maximum supported upload size is 25 MB.")
    if row_count is not None and row_count > MAX_UPLOAD_ROWS:
        raise ValueError(
            f"Too many rows ({row_count:,}). Maximum supported upload size is {MAX_UPLOAD_ROWS:,} rows."
        )


def paginate_dataframe(df: pd.DataFrame, page: int, page_size: int) -> tuple[pd.DataFrame, int, int, int]:
    """Return (page_slice, clamped_page, total_pages, start_index_1based)."""
    total = len(df)
    if total == 0:
        return df, 1, 1, 0
    total_pages = max(1, math.ceil(total / page_size))
    clamped = max(1, min(int(page), total_pages))
    start = (clamped - 1) * page_size
    return df.iloc[start:start + page_size], clamped, total_pages, start + 1


@st.cache_data(show_spinner=False, ttl=300, max_entries=8)
def load_upload_workspace(raw_bytes: bytes, filename: str, snapshot: str):
    validate_upload_limits(raw_bytes)
    with log_duration(LOGGER, "app.load_upload", file_name=filename, snapshot_date=snapshot):
        lower = filename.lower()
        if lower.endswith(".csv"):
            raw_df = pd.read_csv(io.BytesIO(raw_bytes))
        elif lower.endswith((".xlsx", ".xls")):
            raw_df = pd.read_excel(io.BytesIO(raw_bytes))
        else:
            raise ValueError("Unsupported file type. Upload a .csv, .xlsx, or .xls file.")

        validate_upload_limits(raw_bytes, len(raw_df))
        tx, cleaning = clean_transactions(raw_df)
        if len(tx) == 0:
            raise ValueError("No valid transactions remained after cleaning.")
        rfm = customer_rfm(tx, snapshot)
        cohort = cohort_retention(tx)
        rfm, model_res, model_error = _attach_models_and_shap(tx, rfm, snapshot)
        cleaning["origin"] = f"uploaded:{filename}"
        return tx, rfm, cohort, model_res, model_error, cleaning


@st.cache_data(show_spinner=False, ttl=300, max_entries=4)
def load_postgres_workspace(snapshot: str = "2026-06-18"):
    with log_duration(LOGGER, "app.load_postgres", snapshot_date=snapshot):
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


def _fast_cohort(cleaned_tx: pd.DataFrame) -> pd.DataFrame:
    """Compute cohort retention on already-cleaned transactions without re-parsing dates."""
    if cleaned_tx.empty:
        return pd.DataFrame(columns=["cohort_month", "month_index", "active_customers", "cohort_size", "retention_rate"])
    tx_d = cleaned_tx[["customer_id", "transaction_date"]]
    first = tx_d.groupby("customer_id")["transaction_date"].min()
    first_ym = first.dt.year * 12 + first.dt.month
    act_ym = tx_d["transaction_date"].dt.year * 12 + tx_d["transaction_date"].dt.month
    cust_first_ym = tx_d["customer_id"].map(first_ym)
    cohort_month = tx_d["customer_id"].map(first.dt.to_period("M").astype(str))
    month_index = (act_ym - cust_first_ym).astype(int)
    work = pd.DataFrame({
        "customer_id": tx_d["customer_id"].values,
        "cohort_month": cohort_month.values,
        "month_index": month_index.values,
    })
    counts = work.groupby(["cohort_month", "month_index"])["customer_id"].nunique().reset_index(name="active_customers")
    sizes = work.groupby("cohort_month")["customer_id"].nunique().rename("cohort_size")
    out = counts.join(sizes, on="cohort_month")
    out["retention_rate"] = out["active_customers"] / out["cohort_size"]
    return out.sort_values(["cohort_month", "month_index"]).reset_index(drop=True)


def _segments_excel_bytes(rfm: pd.DataFrame) -> bytes:
    out = rfm.rename(columns={"customer_id": "CustomerID"}).copy()
    if "ChurnProbability" not in out.columns:
        out["ChurnProbability"] = out["ChurnEvent"].astype(float)
    cols = ["CustomerID", "Recency", "Frequency", "Monetary", "Segment", "ChurnProbability"]
    buf = io.BytesIO()
    out[cols].to_excel(buf, index=False, sheet_name="Customer Segments", engine="openpyxl")
    return buf.getvalue()


def _eda_json_bytes(tx: pd.DataFrame, snapshot: str) -> bytes:
    return json.dumps(run_eda_on_frame(tx, snapshot), indent=2).encode("utf-8")


def _model_json_bytes(model_res: dict) -> bytes:
    serializable = {k: v for k, v in model_res.items() if k not in {"models", "customer_outputs"}}
    return json.dumps(serializable, indent=2).encode("utf-8")


# ---------------------------------------------------------------------------
# UI PRIMITIVES (ZERO DOUBLE-RERUN CALLBACKS)
# ---------------------------------------------------------------------------
def _set_screen(screen: str, mode: str | None = None) -> None:
    st.session_state["screen"] = screen
    if mode is not None:
        st.session_state["mode"] = mode


def _set_nav(page: str) -> None:
    st.session_state["nav"] = page


def _reset_state() -> None:
    for key, val in STATE_DEFAULTS.items():
        st.session_state[key] = val
    for cache_key in ("_cache_xlsx", "_cache_eda", "_cache_model", "_cache_seg_csv", "_cache_key"):
        st.session_state.pop(cache_key, None)


def _go(screen: str, **kwargs) -> None:
    st.session_state["screen"] = screen
    for k, v in kwargs.items():
        st.session_state[k] = v


def _nav(page: str) -> None:
    st.session_state["nav"] = page


def _reset_workspace() -> None:
    _reset_state()


def _kpi_strip(items: list[tuple[str, str, str, str]]) -> None:
    """Render a unified hairline KPI ledger strip: (label, value, sub, tone)."""
    cols = len(items)
    cells = "".join(
        f'<div class="kpi-cell">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-val">{value}</div>'
        f'<div class="kpi-sub {tone}">{sub}</div>'
        f'</div>'
        for label, value, sub, tone in items
    )
    st.markdown(f'<div class="kpi-strip" style="--cols:{cols};">{cells}</div>', unsafe_allow_html=True)


def _empty_state(title: str, body: str) -> None:
    st.markdown(
        f'<div class="empty-state">'
        f'<div class="empty-title">{title}</div>'
        f'<div class="empty-body">{body}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _reset_filters() -> None:
    st.session_state["filter_segs"] = list(SEGMENT_ORDER)
    st.session_state["filter_tiers"] = ["Low", "Medium", "High"]


def _page_header(eyebrow: str, title: str, insight: str) -> None:
    st.markdown(
        f'<div class="page-eyebrow">{eyebrow}</div>'
        f'<h1 class="page-title">{title}</h1>'
        f'<div class="page-insight">{insight}</div>',
        unsafe_allow_html=True,
    )


def _rail_badge(mode: str | None) -> str:
    if mode == "postgres":
        return '<div class="rail-chip pg">PG · LIVE</div>'
    if mode == "upload":
        return '<div class="rail-chip upload">CSV · UPLOAD</div>'
    return '<div class="rail-chip">DEMO · SEED 42</div>'


def _quantile_score(value: float, series: pd.Series, higher_is_better: bool) -> int:
    edges = np.quantile(series.astype(float), [0.2, 0.4, 0.6, 0.8])
    bucket = int(np.searchsorted(edges, value, side="right")) + 1
    return bucket if higher_is_better else 6 - bucket


# ---------------------------------------------------------------------------
# SCREEN: WELCOME (EDITORIAL DOSSIER COVER)
# ---------------------------------------------------------------------------
def render_welcome():
    db_ready = is_db_configured()
    right_status = (
        '<span class="masthead-dot"></span>POSTGRESQL DETECTED · ZERO PII'
        if db_ready
        else '<span class="masthead-dot"></span>SYNTHETIC SEED 42 · ZERO PII'
    )
    st.markdown(
        f'<div class="masthead">'
        f'<span>RETENTION BI · V1.1 LEDGER</span>'
        f'<span>{right_status}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.45, 1], gap="large")
    with left:
        st.markdown(
            '<h1 class="cover-headline">Know which customers leave <em>before</em> the quarter ends.</h1>'
            '<p class="cover-lead">'
            'A reconciled retention ledger combining canonical RFM segmentation, monthly cohort decay, '
            'statistical validation, and a leak-free 90-day forward churn model.'
            '</p>',
            unsafe_allow_html=True,
        )
        if db_ready:
            b1, b2, b3 = st.columns([1.25, 1.15, 1.1])
            with b1:
                st.button("Connect PostgreSQL", type="primary", width="stretch", on_click=_set_screen, args=("loading", "postgres"))
            with b2:
                st.button("Explore Demo", width="stretch", on_click=_set_screen, args=("loading", "demo"))
            with b3:
                st.button("Upload Ledger", width="stretch", on_click=_set_screen, args=("upload", "upload"))
        else:
            b1, b2, _ = st.columns([1.2, 1.2, 1.2])
            with b1:
                st.button("Explore Demo", type="primary", width="stretch", on_click=_set_screen, args=("loading", "demo"))
            with b2:
                st.button("Upload Ledger", width="stretch", on_click=_set_screen, args=("upload", "upload"))

    with right:
        st.markdown(
            '<div class="spec-panel">'
            '<div class="spec-panel-head">System Specification</div>'
            '<div class="spec-row"><span class="spec-key">Predictive target</span><span class="spec-val">90d forward churn</span></div>'
            '<div class="spec-row"><span class="spec-key">Model pair</span><span class="spec-val">LogReg vs. XGBoost</span></div>'
            '<div class="spec-row"><span class="spec-key">Explainability</span><span class="spec-val">Live SHAP · 11 features</span></div>'
            '<div class="spec-row"><span class="spec-key">Segmentation</span><span class="spec-val">7 canonical RFM tiers</span></div>'
            '<div class="spec-row"><span class="spec-key">Validation</span><span class="spec-val">SQL ↔ Pandas · Wilson CI</span></div>'
            '<div class="spec-row"><span class="spec-key">Privacy policy</span><span class="spec-val">No PII in ML or UI</span></div>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="wf-grid">'
        '<div class="wf-col">'
        '<div class="wf-num">01 / INGEST</div>'
        '<div class="wf-title">Clean ledger input</div>'
        '<div class="wf-body">Runs out of the box on the seed-42 synthetic dataset, connects to PostgreSQL via DATABASE_URL, or validates your own CSV/Excel file.</div>'
        '</div>'
        '<div class="wf-col">'
        '<div class="wf-num">02 / DIAGNOSE</div>'
        '<div class="wf-title">Leak-free forecasting</div>'
        '<div class="wf-body">Computes features strictly before the cutoff date, evaluates future 90-day churn on held-out accounts, and attributes risk via SHAP.</div>'
        '</div>'
        '<div class="wf-col">'
        '<div class="wf-num">03 / ACT</div>'
        '<div class="wf-title">Prioritize & export</div>'
        '<div class="wf-body">Filter segments across every chart, stress-test customer profiles in the simulator, and export PII-free Excel/CSV/JSON artifacts.</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# SCREEN: UPLOAD
# ---------------------------------------------------------------------------
def render_upload():
    _, center, _ = st.columns([0.9, 2.2, 0.9])
    with center:
        if st.button("← Back to cover", on_click=_set_screen, args=("welcome",)):
            pass

        _page_header(
            "DATA INGESTION · CSV / EXCEL",
            "Upload your transaction ledger",
            "Files are cleaned in memory, validated against the six canonical columns, and never persisted to disk.",
        )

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
            help="Reference date for Recency and the end of the 90-day forward outcome window.",
        )
        uploaded = st.file_uploader("Select a .csv, .xlsx, or .xls file", type=["csv", "xlsx", "xls"])

        if uploaded is not None:
            if st.button("Run Analysis", type="primary", width="stretch"):
                now = time.monotonic()
                last = st.session_state.get("_last_upload_ts", 0.0)
                if now - last < UPLOAD_COOLDOWN_SECONDS:
                    st.warning("Please wait a couple of seconds before re-uploading.")
                else:
                    raw_bytes = uploaded.read()
                    try:
                        validate_upload_limits(raw_bytes)
                    except ValueError as exc:
                        st.error(str(exc))
                    else:
                        st.session_state["_last_upload_ts"] = now
                        st.session_state["_upload_bytes"] = raw_bytes
                        st.session_state["_upload_name"] = uploaded.name
                        st.session_state["_upload_snapshot"] = snapshot.strftime("%Y-%m-%d")
                        _go("loading", mode="upload")

        st.divider()
        st.caption("No file handy? Open the built-in synthetic ledger instead.")
        if st.button("Explore Demo Dataset", on_click=_set_screen, args=("loading", "demo")):
            pass


# ---------------------------------------------------------------------------
# SCREEN: LOADING
# ---------------------------------------------------------------------------
def render_loading():
    mode = st.session_state["mode"]
    st.markdown(
        '<div class="page-eyebrow">PREPARING WORKSPACE</div>'
        '<h1 class="page-title">Building the retention ledger…</h1>',
        unsafe_allow_html=True,
    )
    progress = st.progress(15, text="Loading transaction records…")
    skeleton = st.empty()
    skeleton.markdown(
        '<div class="skeleton-grid">'
        '<div class="skeleton-card"></div><div class="skeleton-card"></div>'
        '<div class="skeleton-card"></div><div class="skeleton-card"></div>'
        '</div>'
        '<div class="skeleton-chart"></div>',
        unsafe_allow_html=True,
    )

    try:
        if mode == "postgres":
            snapshot = st.session_state.get("snapshot_date", DEFAULT_SNAPSHOT.strftime("%Y-%m-%d"))
            progress.progress(45, text="Querying PostgreSQL RFM, cohorts, and transactions…")
            tx, rfm, cohort, model_res, model_error, cleaning = load_postgres_workspace(snapshot)
            source_label = f"PostgreSQL · {len(rfm):,} accounts"
        elif mode == "upload":
            raw_bytes = st.session_state.get("_upload_bytes")
            name = st.session_state.get("_upload_name", "upload.csv")
            snapshot = st.session_state.get("_upload_snapshot", DEFAULT_SNAPSHOT.strftime("%Y-%m-%d"))
            if not raw_bytes:
                raise ValueError("No uploaded file found in session. Please upload again.")
            progress.progress(45, text=f"Cleaning and validating {name}…")
            tx, rfm, cohort, model_res, model_error, cleaning = load_upload_workspace(raw_bytes, name, snapshot)
            source_label = f"{name} · {len(rfm):,} accounts"
        else:
            snapshot = DEFAULT_SNAPSHOT.strftime("%Y-%m-%d")
            progress.progress(45, text="Training 90-day forward churn model and SHAP attributions…")
            tx, rfm, cohort, model_res, model_error, cleaning = load_demo_workspace(snapshot)
            source_label = f"Synthetic demo · {len(rfm):,} accounts"
        progress.progress(100, text="Done.")
    except Exception as exc:
        skeleton.empty()
        progress.empty()
        LOGGER.exception("app.load_failed", extra={"mode": mode})
        st.error(f"Could not load data: {exc}")
        c1, c2 = st.columns(2)
        with c1:
            st.button("← Back to cover", width="stretch", on_click=_reset_state)
        with c2:
            if mode != "demo":
                st.button("Open Demo Dataset instead", type="primary", width="stretch", on_click=_set_screen, args=("loading", "demo"))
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
        "screen": "workspace",
    })
    st.session_state.pop("_cache_xlsx", None)
    st.session_state.pop("_cache_eda", None)
    st.session_state.pop("_cache_model", None)
    skeleton.empty()
    progress.empty()
    render_workspace()


# ---------------------------------------------------------------------------
# SIDEBAR RAIL
# ---------------------------------------------------------------------------
def render_sidebar():
    with st.sidebar:
        st.markdown('<div class="rail-brand">Retention<span>OS</span></div>', unsafe_allow_html=True)
        st.markdown(_rail_badge(st.session_state["mode"]), unsafe_allow_html=True)
        st.caption(f"{st.session_state['source_label']}\nSnapshot {st.session_state['snapshot_date']}")

        st.divider()
        st.markdown(
            "<div style='font-family:JetBrains Mono,monospace;font-size:0.64rem;letter-spacing:0.1em;"
            "text-transform:uppercase;color:#78716C;margin-bottom:0.4rem;'>Sections</div>",
            unsafe_allow_html=True,
        )
        pages = [
            ("overview", "01  Overview"),
            ("segments", "02  Segments"),
            ("churn",    "03  Churn Forecast"),
            ("cohort",   "04  Cohort Retention"),
            ("pipeline", "05  Pipeline & Exports"),
        ]
        current = st.session_state["nav"]
        for key, label in pages:
            st.button(
                label,
                key=f"nav_{key}",
                type=("primary" if current == key else "secondary"),
                width="stretch",
                on_click=_set_nav,
                args=(key,),
            )

        st.divider()
        st.markdown(
            "<div style='font-family:JetBrains Mono,monospace;font-size:0.64rem;letter-spacing:0.1em;"
            "text-transform:uppercase;color:#78716C;margin-bottom:0.35rem;'>Filters</div>",
            unsafe_allow_html=True,
        )
        selected_segs = st.multiselect(
            "RFM Segments",
            SEGMENT_ORDER,
            default=st.session_state.get("filter_segs", SEGMENT_ORDER),
            key="filter_segs",
            placeholder="Select segments…",
        )
        selected_tiers = st.multiselect(
            "Risk Tier",
            ["Low", "Medium", "High"],
            default=st.session_state.get("filter_tiers", ["Low", "Medium", "High"]),
            key="filter_tiers",
            placeholder="Select risk tiers…",
        )

        st.divider()
        st.button("← Reset session", width="stretch", on_click=_reset_state)

        return selected_segs, selected_tiers


# ---------------------------------------------------------------------------
# PAGE 01: OVERVIEW
# ---------------------------------------------------------------------------
def page_overview(filtered_rfm, filtered_tx, full_rfm, mode):
    metrics = kpis(filtered_rfm)
    at_risk_count = int(filtered_rfm["Segment"].isin(["At Risk", "Can't Lose Them"]).sum())
    rar = metrics["revenue_at_risk"]
    champs_rev = float(filtered_rfm.loc[filtered_rfm["Segment"] == "Champions", "Monetary"].sum())
    champ_share = champs_rev / metrics["revenue"] if metrics["revenue"] else 0.0
    rar_share = rar / metrics["revenue"] if metrics["revenue"] else 0.0

    filter_tag = "FILTERED VIEW" if len(filtered_rfm) != len(full_rfm) else "FULL PORTFOLIO"
    _page_header(
        f"SECTION 01 · {filter_tag} · {mode.upper()}",
        "Executive Overview",
        f"Across {len(filtered_rfm):,} accounts and {len(filtered_tx):,} orders, Champions generate "
        f"{champ_share:.1%} of gross revenue while {at_risk_count:,} recoverable accounts hold "
        f"${rar:,.0f} ({rar_share:.1%}) at risk.",
    )

    if at_risk_count:
        st.markdown(
            f'<div class="ledger-notice"><b>Exposure alert:</b> {at_risk_count:,} accounts in '
            f'<i>At Risk</i> and <i>Can\'t Lose Them</i> represent <b>${rar:,.2f}</b> in historical '
            f'spend requiring win-back triage.</div>',
            unsafe_allow_html=True,
        )

    _kpi_strip([
        ("Gross Revenue", f"${metrics['revenue']:,.0f}", f"{len(filtered_tx):,} distinct orders", ""),
        ("Active Accounts", f"{metrics['customers']:,}", f"of {len(full_rfm):,} total", ""),
        ("Avg Order Value", f"${metrics['aov']:,.2f}", "revenue / orders", ""),
        ("Customer LTV", f"${metrics['ltv']:,.2f}", "mean historical spend", ""),
    ])
    _kpi_strip([
        ("90d Inactivity Rate", f"{metrics['churn_rate']:.1%}", "eligible repeat buyers (F ≥ 2)", "neg"),
        ("Repeat Purchase Rate", f"{metrics['repeat_purchase_rate']:.1%}", "customers with 2+ orders", "pos"),
        ("Champions Revenue", f"${champs_rev:,.0f}", f"{champ_share:.1%} share of GMV", "pos"),
        ("Revenue at Risk", f"${rar:,.0f}", f"{at_risk_count:,} accounts flagged", "warn"),
    ])

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1.05, 1], gap="large")

    with c1:
        seg_df = filtered_rfm.groupby("Segment", as_index=False).agg(
            Revenue=("Monetary", "sum"),
            Customers=("customer_id", "count"),
        )
        top_seg = seg_df.sort_values("Revenue", ascending=False).iloc[0]
        st.markdown('<div class="sec-head">Revenue by RFM segment</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="sec-note">{top_seg["Segment"]} leads with ${top_seg["Revenue"]:,.0f} '
            f'across {int(top_seg["Customers"]):,} accounts.</div>',
            unsafe_allow_html=True,
        )
        bar = _apply_editorial_chart(
            alt.Chart(seg_df)
            .mark_bar(cornerRadiusEnd=2, height=22)
            .encode(
                x=alt.X("Revenue:Q", title=None, axis=alt.Axis(format="$,.0f")),
                y=alt.Y("Segment:N", sort=SEGMENT_ORDER, title=None),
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
            .properties(height=295)
        )
        st.altair_chart(bar, width="stretch")

    with c2:
        tx_m = filtered_tx.copy()
        tx_m["month"] = pd.to_datetime(tx_m["transaction_date"]).dt.to_period("M").astype(str)
        mrr = (
            tx_m.groupby("month", as_index=False)
            .agg(Revenue=("order_amount", "sum"), Orders=("transaction_id", "nunique"))
            .sort_values("month")
        )
        peak = mrr.loc[mrr["Revenue"].idxmax()]
        st.markdown('<div class="sec-head">Monthly revenue trajectory</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="sec-note">Peaked at ${peak["Revenue"]:,.0f} in {peak["month"]} '
            f'({int(peak["Orders"]):,} orders); final month may be partial.</div>',
            unsafe_allow_html=True,
        )
        line = _apply_editorial_chart(
            alt.Chart(mrr)
            .mark_area(
                line={"color": ACCENT, "strokeWidth": 2.2},
                color=alt.Gradient(
                    gradient="linear",
                    stops=[
                        alt.GradientStop(color="rgba(39, 206, 183, 0.28)", offset=0),
                        alt.GradientStop(color="rgba(39, 206, 183, 0.0)", offset=1),
                    ],
                    x1=1, x2=1, y1=1, y2=0,
                ),
            )
            .encode(
                x=alt.X("month:N", title=None, axis=alt.Axis(labelAngle=-35)),
                y=alt.Y("Revenue:Q", title=None, axis=alt.Axis(format="$,.0f")),
                tooltip=[
                    "month:N",
                    alt.Tooltip("Revenue:Q", format="$,.2f"),
                    alt.Tooltip("Orders:Q", format=","),
                ],
            )
            .properties(height=295)
        )
        st.altair_chart(line, width="stretch")


# ---------------------------------------------------------------------------
# PAGE 02: SEGMENTS
# ---------------------------------------------------------------------------
def page_segments(filtered_rfm):
    _page_header(
        "SECTION 02 · BEHAVIORAL CLUSTERING",
        "Customer Segments",
        "Every customer is ranked into quintiles (lower Recency = higher R score; higher Frequency/Monetary = higher F/M) and mapped to one of seven canonical segments.",
    )

    st.markdown('<div class="sec-head">Recency vs. frequency landscape (bubble area = spend)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-note">High-value defection sits in the bottom-right quadrant: elevated order history with long days since last purchase.</div>',
        unsafe_allow_html=True,
    )
    scatter_df = filtered_rfm[["customer_id", "Segment", "RFM_Score", "Recency", "Frequency", "Monetary", "ChurnProbability"]]
    scatter = _apply_editorial_chart(
        alt.Chart(scatter_df)
        .mark_circle(opacity=0.65, stroke=SURFACE, strokeWidth=0.4)
        .encode(
            x=alt.X("Recency:Q", title="Recency (days since last order)", scale=alt.Scale(zero=False)),
            y=alt.Y("Frequency:Q", title="Frequency (distinct orders)", scale=alt.Scale(zero=False)),
            size=alt.Size("Monetary:Q", scale=alt.Scale(range=[22, 460]), legend=None),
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
                alt.Tooltip("ChurnProbability:Q", title="Churn risk", format=".1%"),
            ],
        )
        .properties(height=360, usermeta={"embedOptions": {"renderer": "canvas", "actions": False}})
        .interactive()
    )
    st.altair_chart(scatter, width="stretch")

    st.divider()
    st.markdown('<div class="sec-head">Segment ledger & retention playbooks</div>', unsafe_allow_html=True)
    total_rev = filtered_rfm["Monetary"].sum()
    matrix = filtered_rfm.groupby("Segment", as_index=False).agg(
        Customers=("customer_id", "count"),
        Revenue=("Monetary", "sum"),
        Avg_Recency=("Recency", "mean"),
        Avg_Orders=("Frequency", "mean"),
        Avg_Spend=("Monetary", "mean"),
        Avg_Risk=("ChurnProbability", "mean"),
    )
    matrix["Share_Rev"] = matrix["Revenue"] / total_rev if total_rev else 0.0
    matrix["Playbook"] = matrix["Segment"].map(PLAYBOOKS)
    order_map = {s: i for i, s in enumerate(SEGMENT_ORDER)}
    matrix = matrix.sort_values("Segment", key=lambda col: col.map(order_map))

    st.dataframe(
        matrix,
        width="stretch",
        hide_index=True,
        column_config={
            "Segment": st.column_config.TextColumn("Segment"),
            "Customers": st.column_config.NumberColumn("Accounts", format="%d"),
            "Revenue": st.column_config.NumberColumn("Revenue", format="$%.2f"),
            "Share_Rev": st.column_config.ProgressColumn("Rev Share", format="%.1f%%", min_value=0.0, max_value=1.0),
            "Avg_Recency": st.column_config.NumberColumn("Avg R (d)", format="%.0f"),
            "Avg_Orders": st.column_config.NumberColumn("Avg F", format="%.1f"),
            "Avg_Spend": st.column_config.NumberColumn("Avg LTV", format="$%.2f"),
            "Avg_Risk": st.column_config.ProgressColumn("Mean Risk", format="%.0f%%", min_value=0.0, max_value=1.0),
            "Playbook": st.column_config.TextColumn("Recommended Action"),
        },
    )

    st.divider()
    st.markdown(f'<div class="sec-head">Customer directory · no PII ({len(filtered_rfm):,} rows)</div>', unsafe_allow_html=True)
    cols = ["customer_id", "Segment", "RFM_Score", "Recency", "Frequency", "Monetary", "ChurnProbability", "RiskTier"]
    cols_present = [c for c in cols if c in filtered_rfm.columns]

    # Batched search form prevents laggy rerun-per-keystroke filtering.
    with st.form("directory_search_form", clear_on_submit=False, border=False):
        s_col, sz_col, btn_col = st.columns([2.2, 0.9, 0.7])
        with s_col:
            search_q = st.text_input(
                "Search Customer ID or Segment",
                value=st.session_state.get("dir_search", ""),
                placeholder="e.g. 1042 or Champions (press Enter to apply)",
                label_visibility="collapsed",
            )
        with sz_col:
            page_size = st.selectbox(
                "Rows per page",
                [25, 50, 100],
                index=[25, 50, 100].index(st.session_state.get("dir_page_size", 50)),
                label_visibility="collapsed",
            )
        with btn_col:
            apply_search = st.form_submit_button("Apply", width="stretch")
    if apply_search:
        st.session_state["dir_search"] = search_q.strip()
        st.session_state["dir_page_size"] = page_size
        st.session_state["dir_page"] = 1

    active_query = st.session_state.get("dir_search", "")
    active_size = st.session_state.get("dir_page_size", 50)
    dir_df = filtered_rfm[cols_present].sort_values("Monetary", ascending=False)
    if active_query:
        q_low = active_query.lower()
        dir_df = dir_df[
            dir_df["customer_id"].astype(str).str.contains(q_low, regex=False)
            | dir_df["Segment"].astype(str).str.lower().str.contains(q_low, regex=False)
            | dir_df["RFM_Score"].astype(str).str.contains(q_low, regex=False)
        ]

    if dir_df.empty:
        _empty_state(
            "No matching customers",
            f"No rows matched '{active_query}'. Clear the search query or widen your sidebar filters.",
        )
    else:
        total_pages = max(1, math.ceil(len(dir_df) / active_size))
        pg_col, info_col = st.columns([1, 3])
        with pg_col:
            cur_page = st.number_input(
                "Page",
                min_value=1,
                max_value=total_pages,
                value=min(st.session_state.get("dir_page", 1), total_pages),
                step=1,
                label_visibility="collapsed",
            )
        page_df, cur_page, total_pages, start_1 = paginate_dataframe(dir_df, int(cur_page), active_size)
        st.session_state["dir_page"] = cur_page
        with info_col:
            end_1 = start_1 + len(page_df) - 1
            st.caption(f"Showing **{start_1:,}–{end_1:,}** of **{len(dir_df):,}** accounts · Page **{cur_page}** of **{total_pages}**")

        st.dataframe(
            page_df,
            width="stretch",
            hide_index=True,
            column_config={
                "customer_id": st.column_config.NumberColumn("Customer ID", format="%d"),
                "RFM_Score": st.column_config.TextColumn("RFM"),
                "Recency": st.column_config.NumberColumn("Recency (d)", format="%d"),
                "Frequency": st.column_config.NumberColumn("Orders", format="%d"),
                "Monetary": st.column_config.NumberColumn("Spend", format="$%.2f"),
                "ChurnProbability": st.column_config.ProgressColumn("90d Churn Risk", min_value=0.0, max_value=1.0, format="%.1f%%"),
                "RiskTier": st.column_config.TextColumn("Tier"),
            },
        )

    d1, d2, _ = st.columns([1, 1.2, 2])
    with d1:
        st.download_button(
            "Export CSV",
            filtered_rfm[cols_present].to_csv(index=False).encode("utf-8"),
            "customer_segments_filtered.csv",
            "text/csv",
            width="stretch",
        )
    with d2:
        xlsx_key = (tuple(filtered_rfm["customer_id"].values[:5]), len(filtered_rfm))
        cached_filt = st.session_state.get("_cache_filt_xlsx")
        if cached_filt and cached_filt[0] == xlsx_key:
            xlsx_bytes = cached_filt[1]
        else:
            if st.button("Prepare Excel (.xlsx)", width="stretch"):
                st.session_state["_cache_filt_xlsx"] = (xlsx_key, _segments_excel_bytes(filtered_rfm))
                xlsx_bytes = st.session_state["_cache_filt_xlsx"][1]
            else:
                xlsx_bytes = None
        if xlsx_bytes is not None:
            st.download_button(
                "Download Excel (.xlsx)",
                xlsx_bytes,
                "customer_segments.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )


# ---------------------------------------------------------------------------
# PAGE 03: CHURN FORECAST (TEMPORAL LEAK-FREE V1.1)
# ---------------------------------------------------------------------------
@st.fragment
def _render_simulator_fragment(
    recency_series: pd.Series,
    freq_series: pd.Series,
    mon_series: pd.Series,
    xgb_model,
) -> None:
    """Isolated fragment so slider drags re-score in <10ms without redrawing the page."""
    s1, s2 = st.columns([1.15, 1], gap="large")
    with s1:
        max_r = max(240, int(recency_series.max()))
        max_f = max(25, int(freq_series.max()))
        max_m = max(3000, int(mon_series.max()))
        c_a, c_b = st.columns(2)
        with c_a:
            sim_r = st.slider("Recency (days since order)", 0, max_r, min(45, max_r))
            sim_f = st.slider("Frequency (orders)", 1, max_f, min(5, max_f))
            sim_cats = st.slider("Distinct categories", 1, 6, 3)
        with c_b:
            sim_m = st.slider("Total spend ($)", 10, max_m, min(520, max_m), step=10)
            sim_gap = st.slider("Avg days between orders", 0, 180, 28)
            sim_tenure = st.slider("Tenure (days)", 1, 540, 210)

    with s2:
        r_sc = _quantile_score(sim_r, recency_series, higher_is_better=False)
        f_sc = _quantile_score(sim_f, freq_series, higher_is_better=True)
        m_sc = _quantile_score(sim_m, mon_series, higher_is_better=True)
        sim_aov = sim_m / sim_f
        eff_gap = 0.0 if sim_f == 1 else float(sim_gap)
        eff_tenure = max(float(sim_tenure), float(sim_r))
        order_rate = sim_f / max(eff_tenure / 30.0, 1.0)

        sim_row = pd.DataFrame([{
            "Recency": sim_r,
            "Frequency": sim_f,
            "Monetary": sim_m,
            "avg_order_value": sim_aov,
            "purchase_interval_avg": eff_gap,
            "tenure_days": eff_tenure,
            "order_rate_per_month": order_rate,
            "category_count": float(sim_cats),
            "R_score": r_sc,
            "F_score": f_sc,
            "M_score": m_sc,
        }])[FEATURE_COLUMNS]

        prob = float(xgb_model.predict_proba(sim_row)[0, 1])
        tier = classify_risk_tier(prob)
        color = RISK_COLORS[tier]

        if f_sc >= 4 and r_sc <= 2:
            seg_name = "Can't Lose Them"
        elif r_sc <= 2 and f_sc == 3:
            seg_name = "At Risk"
        elif r_sc == 3 and f_sc == 3:
            seg_name = "Needs Attention"
        elif r_sc >= 4 and f_sc >= 4:
            seg_name = "Champions"
        elif r_sc >= 4 and f_sc <= 2:
            seg_name = "Promising / New"
        elif r_sc >= 3 and f_sc >= 3:
            seg_name = "Loyal Customers"
        else:
            seg_name = "Hibernating / Lost"

        elig_note = "" if sim_f >= 2 else " (F=1: outside repeat-buyer training cohort)"
        st.markdown(
            f'<div class="sim-panel">'
            f'<div class="win-block-tag">Predicted 90-day churn probability{elig_note}</div>'
            f'<div class="sim-prob" style="color:{color};">{prob:.1%}</div>'
            f'<div style="font-family:Inter,sans-serif;font-size:0.78rem;font-weight:600;color:{color};text-transform:uppercase;letter-spacing:0.06em;">'
            f'{tier} risk · {seg_name}</div>'
            f'<div class="sim-bar-track"><div class="sim-bar-fill" style="width:{prob * 100:.1f}%;background:{color};"></div></div>'
            f'<div class="sim-kv"><span>RFM Score</span><b>{r_sc}{f_sc}{m_sc}</b></div>'
            f'<div class="sim-kv"><span>Avg Order Value</span><b>${sim_aov:,.2f}</b></div>'
            f'<div class="sim-kv"><span>Cadence</span><b>{order_rate:.2f} orders/mo</b></div>'
            f'<div style="font-size:0.83rem;color:#A3AEC2;margin-top:0.85rem;line-height:1.5;">'
            f'<b style="color:#F1F3F7;">Suggested action:</b> {PLAYBOOKS[seg_name]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def page_churn(filtered_rfm, full_rfm, model_res, model_error):
    is_temporal = bool(model_res and model_res.get("training_mode") == "temporal_forward")
    mode_tag = "LEAK-FREE TEMPORAL MODEL" if is_temporal else "SNAPSHOT FALLBACK"

    if model_res and "xgboost" in model_res and "error" not in model_res["xgboost"]:
        xgb = model_res["xgboost"]
        base = model_res["baseline"]
        delta_auc = xgb["roc_auc"] - base["roc_auc"]
        insight = (
            f"XGBoost achieves {xgb['roc_auc']:.3f} held-out ROC-AUC vs. {base['roc_auc']:.3f} "
            f"for Logistic Regression ({delta_auc:+.3f} lift) on strictly past behavioral features."
        )
    else:
        insight = model_error or "Model output is unavailable for the loaded dataset."

    _page_header(f"SECTION 03 · {mode_tag}", "90-Day Churn Forecast", insight)

    if model_res and "window" in model_res:
        win = model_res["window"]
        if is_temporal:
            st.markdown(
                f'<div class="window-strip">'
                f'<div><div class="win-block-tag">Observation Window (Features Only)</div>'
                f'<div class="win-block-main">Orders ≤ {win["cutoff_date"]} · {win["eligible_customers"]:,} repeat buyers (F ≥ {win["min_frequency"]})</div></div>'
                f'<div class="win-arrow">→</div>'
                f'<div><div class="win-block-tag">Outcome Window (Churn Target)</div>'
                f'<div class="win-block-main">Next {win["horizon_days"]}d through {win["snapshot_date"]}</div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.warning(win.get("note", "Temporal split fell back to snapshot rule."))

    if model_res and "xgboost" in model_res and "error" not in model_res["xgboost"]:
        xgb = model_res["xgboost"]
        base = model_res["baseline"]
        imb = model_res["imbalance"]
        thresh = model_res.get("threshold", 0.5)
        st.markdown('<div class="sec-head">Model comparison on held-out test set</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="sec-note">Identical 80/20 stratified split (seed 42) · imbalance {imb["ratio_negative_to_positive"]:.2f}:1 · '
            f'decision threshold <b>{thresh:.3f}</b> selected from {model_res.get("threshold_source", "oof").replace("_", " ")}.</div>',
            unsafe_allow_html=True,
        )

        def _cm_str(cm):
            return f"TN {cm[0][0]} · FP {cm[0][1]} · FN {cm[1][0]} · TP {cm[1][1]}" if len(cm) == 2 else str(cm)

        comp_df = pd.DataFrame([
            {
                "Model": "Logistic Regression (Baseline)",
                "Test_AUC": base["roc_auc"],
                "CV_AUC": f"{base['cv_roc_auc']['mean']:.3f} ± {base['cv_roc_auc']['std']:.3f}" if base.get("cv_roc_auc") else "—",
                "AP": base["average_precision"],
                "Precision": base["precision"],
                "Recall": base["recall"],
                "Confusion": _cm_str(base["confusion_matrix"]),
            },
            {
                "Model": "XGBoost (Primary)",
                "Test_AUC": xgb["roc_auc"],
                "CV_AUC": f"{xgb['cv_roc_auc']['mean']:.3f} ± {xgb['cv_roc_auc']['std']:.3f}" if xgb.get("cv_roc_auc") else "—",
                "AP": xgb["average_precision"],
                "Precision": xgb["precision"],
                "Recall": xgb["recall"],
                "Confusion": _cm_str(xgb["confusion_matrix"]),
            },
        ])
        st.dataframe(
            comp_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Test_AUC": st.column_config.NumberColumn("Test ROC-AUC", format="%.4f"),
                "CV_AUC": st.column_config.TextColumn("5-Fold CV AUC"),
                "AP": st.column_config.NumberColumn("Avg Precision", format="%.4f"),
                "Precision": st.column_config.NumberColumn("Precision", format="%.1%"),
                "Recall": st.column_config.NumberColumn("Recall", format="%.1%"),
                "Confusion": st.column_config.TextColumn("Confusion Matrix"),
            },
        )
        st.markdown(
            f'<div class="ledger-note"><b>Methodology note:</b> {model_res.get("leakage_note", "")} '
            f'Repeat buyers (F ≥ 2) are the model-eligible training cohort; single-order buyers are scored cautiously.</div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown('<div class="sec-head">Interactive customer risk simulator</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-note">Queries the trained XGBoost pipeline directly using dataset quintile boundaries and all 11 behavioral features.</div>',
        unsafe_allow_html=True,
    )

    has_xgb = bool(model_res and "models" in model_res and "xgboost" in model_res["models"])
    if has_xgb:
        _render_simulator_fragment(
            full_rfm["Recency"],
            full_rfm["Frequency"],
            full_rfm["Monetary"],
            model_res["models"]["xgboost"],
        )
    else:
        st.warning("Simulator requires a trained XGBoost model.")

    st.divider()
    fc1, fc2 = st.columns([1.1, 1], gap="large")
    with fc1:
        shap_info = (model_res or {}).get("shap") or {}
        shap_map = shap_info.get("global_mean_abs") or {}
        st.markdown('<div class="sec-head">Global feature attribution (live SHAP)</div>', unsafe_allow_html=True)
        if shap_map:
            top_feat = next(iter(shap_map))
            st.markdown(
                f'<div class="sec-note">{top_feat} carries the largest average impact across '
                f'{shap_info.get("sample_rows", 0)} scored customers.</div>',
                unsafe_allow_html=True,
            )
            shap_df = pd.DataFrame([
                {"Feature": k, "Importance": float(v)} for k, v in shap_map.items()
            ])
            shap_chart = _apply_editorial_chart(
                alt.Chart(shap_df)
                .mark_bar(cornerRadiusEnd=4, color=ACCENT, height=16)
                .encode(
                    x=alt.X("Importance:Q", title="Mean |SHAP| impact"),
                    y=alt.Y("Feature:N", sort="-x", title=None),
                    tooltip=["Feature:N", alt.Tooltip("Importance:Q", format=".4f")],
                )
                .properties(height=280)
            )
            st.altair_chart(shap_chart, width="stretch")
        else:
            st.warning(shap_info.get("error") or "SHAP attributions are unavailable.")

    with fc2:
        tier_df = filtered_rfm.groupby("RiskTier", as_index=False).agg(
            Revenue=("Monetary", "sum"),
            Customers=("customer_id", "count"),
        )
        high_rev = float(tier_df.loc[tier_df["RiskTier"] == "High", "Revenue"].sum())
        st.markdown('<div class="sec-head">Revenue exposure by risk tier</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="sec-note">${high_rev:,.0f} sits in High-risk accounts (p &gt; 0.66) under the active filters.</div>',
            unsafe_allow_html=True,
        )
        tier_chart = _apply_editorial_chart(
            alt.Chart(tier_df)
            .mark_bar(cornerRadiusEnd=2, height=34)
            .encode(
                x=alt.X("Revenue:Q", title=None, axis=alt.Axis(format="$,.0f")),
                y=alt.Y("RiskTier:N", sort=["High", "Medium", "Low"], title=None),
                color=alt.Color(
                    "RiskTier:N",
                    scale=alt.Scale(
                        domain=["Low", "Medium", "High"],
                        range=[POSITIVE, WARNING, DANGER],
                    ),
                    legend=None,
                ),
                tooltip=[
                    "RiskTier:N",
                    alt.Tooltip("Revenue:Q", format="$,.2f"),
                    alt.Tooltip("Customers:Q", format=","),
                ],
            )
            .properties(height=280)
        )
        st.altair_chart(tier_chart, width="stretch")

    st.divider()
    st.markdown('<div class="sec-head">Priority win-back queue · Top 50 High-risk accounts</div>', unsafe_allow_html=True)
    queue = (
        filtered_rfm[filtered_rfm["RiskTier"] == "High"]
        .sort_values("Monetary", ascending=False)
        .head(50)
        .copy()
    )
    if queue.empty:
        _empty_state(
            "No High-risk accounts in current view",
            "Great news — zero accounts exceed the 66% churn probability threshold under the active filters.",
        )
    else:
        queue["Playbook"] = queue["Segment"].map(PLAYBOOKS)
        cols = ["customer_id", "Segment", "Recency", "Frequency", "Monetary", "ChurnProbability", "Playbook"]
        st.dataframe(
            queue[cols],
            width="stretch",
            hide_index=True,
            column_config={
                "customer_id": st.column_config.NumberColumn("Customer ID", format="%d"),
                "Recency": st.column_config.NumberColumn("Recency (d)", format="%d"),
                "Frequency": st.column_config.NumberColumn("Orders", format="%d"),
                "Monetary": st.column_config.NumberColumn("Spend", format="$%.2f"),
                "ChurnProbability": st.column_config.ProgressColumn("Churn Prob", min_value=0.0, max_value=1.0, format="%.1f%%"),
                "Playbook": st.column_config.TextColumn("Action"),
            },
        )


# ---------------------------------------------------------------------------
# PAGE 04: COHORT RETENTION
# ---------------------------------------------------------------------------
def page_cohort(cohort: pd.DataFrame, filtered_count: int, total_count: int):
    avg_decay = cohort.groupby("month_index", as_index=False)["retention_rate"].mean().sort_values("month_index")
    decay_map = dict(zip(avg_decay["month_index"].astype(int), avg_decay["retention_rate"].astype(float)))
    m1 = decay_map.get(1)
    insight = (
        f"Average Month-1 retention stands at {m1:.1%} across {cohort['cohort_month'].nunique()} monthly cohorts "
        f"(a {(1 - m1):.1%} drop from acquisition month)."
        if m1 is not None
        else f"Tracking {cohort['cohort_month'].nunique()} cohort(s) across {filtered_count:,} accounts."
    )
    tag = "FILTERED COHORTS" if filtered_count != total_count else "ALL ACQUISITION COHORTS"
    _page_header(f"SECTION 04 · {tag}", "Cohort Retention", insight)

    pivoted = cohort.pivot(index="cohort_month", columns="month_index", values="retention_rate").sort_index()
    pivoted.columns = [f"M{int(c)}" for c in pivoted.columns]

    st.markdown('<div class="sec-head">Triangular retention matrix (%)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-note">Rows represent first-purchase month; columns show the share returning N months later.</div>',
        unsafe_allow_html=True,
    )
    st.dataframe(
        pivoted.style.format("{:.0%}", na_rep="·").background_gradient(cmap=EDITORIAL_CMAP, vmin=0, vmax=1, axis=None),
        width="stretch",
    )

    st.divider()
    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1:
        st.markdown('<div class="sec-head">Average retention decay curve</div>', unsafe_allow_html=True)
        decay_chart = _apply_editorial_chart(
            alt.Chart(avg_decay)
            .mark_line(
                point=alt.OverlayMarkDef(color=ACCENT, size=54, filled=True),
                color=ACCENT,
                strokeWidth=2.3,
            )
            .encode(
                x=alt.X("month_index:Q", title="Months since first order"),
                y=alt.Y(
                    "retention_rate:Q",
                    title="Mean retention rate",
                    axis=alt.Axis(format=".0%"),
                    scale=alt.Scale(domain=[0, 1]),
                ),
                tooltip=["month_index:Q", alt.Tooltip("retention_rate:Q", format=".1%")],
            )
            .properties(height=270)
        )
        st.altair_chart(decay_chart, width="stretch")

    with c2:
        st.markdown('<div class="sec-head">Retention checkpoints</div>', unsafe_allow_html=True)
        rows_html = []
        for idx, lbl in [(1, "Month 1"), (3, "Month 3"), (6, "Month 6"), (12, "Month 12")]:
            if idx in decay_map:
                rows_html.append(
                    f'<div class="spec-row"><span class="spec-key">{lbl} avg retention</span>'
                    f'<span class="spec-val">{decay_map[idx]:.1%}</span></div>'
                )
        rows_html.append(
            f'<div class="spec-row"><span class="spec-key">Cohorts tracked</span>'
            f'<span class="spec-val">{cohort["cohort_month"].nunique()}</span></div>'
        )
        rows_html.append(
            f'<div class="spec-row"><span class="spec-key">Max horizon</span>'
            f'<span class="spec-val">Month {int(cohort["month_index"].max())}</span></div>'
        )
        st.markdown(
            f'<div class="spec-panel"><div class="spec-panel-head">Computed Benchmarks</div>{"".join(rows_html)}</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# PAGE 05: PIPELINE & EXPORTS
# ---------------------------------------------------------------------------
def page_pipeline(tx, rfm, cleaning, model_res, model_error, snapshot, mode):
    _page_header(
        "SECTION 05 · AUDIT & HANDOFF",
        "Pipeline & Exports",
        f"Active source origin is {cleaning.get('origin', mode)} at snapshot {snapshot}. All exports are generated live from session state without PII.",
    )

    _kpi_strip([
        ("Rows Ingested", f"{cleaning.get('rows_before', len(tx)):,}", "raw records", ""),
        ("Duplicates Removed", f"{cleaning.get('duplicate_ids_removed', 0):,}", "matched transaction_id", ""),
        ("Invalid Amounts", f"{cleaning.get('invalid_amounts_removed', 0):,}", "≤ $0 or null", ""),
        ("Clean Fact Rows", f"{len(tx):,}", "loaded to analytics", "pos"),
    ])

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown('<div class="sec-head">Database boundary</div>', unsafe_allow_html=True)
        if mode == "postgres":
            st.markdown(
                '<div class="ledger-note"><b>PostgreSQL live:</b> reading from <code>raw_transactions</code> '
                '(read-only) and executing canonical RFM &amp; cohort SQL queries.</div>',
                unsafe_allow_html=True,
            )
        elif is_db_configured():
            st.markdown(
                '<div class="ledger-note"><b>Credentials detected:</b> return to the cover screen and select '
                '<i>Connect PostgreSQL</i> to query the database directly.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="ledger-note"><b>Standalone mode:</b> running without <code>DATABASE_URL</code> '
                'using local/in-memory or uploaded data. Set <code>DATABASE_URL</code> in <code>.env</code> or '
                'cloud secrets to enable PostgreSQL.</div>',
                unsafe_allow_html=True,
            )

    with c2:
        st.markdown('<div class="sec-head">Model audit</div>', unsafe_allow_html=True)
        if model_res and "xgboost" in model_res and "error" not in model_res["xgboost"]:
            split = model_res.get("split", {})
            imb = model_res.get("imbalance", {})
            st.markdown(
                f'<div class="spec-panel">'
                f'<div class="spec-row"><span class="spec-key">Training mode</span><span class="spec-val">{model_res.get("training_mode", "—")}</span></div>'
                f'<div class="spec-row"><span class="spec-key">Split</span><span class="spec-val">{split.get("train_rows", 0):,} / {split.get("test_rows", 0):,} (seed 42)</span></div>'
                f'<div class="spec-row"><span class="spec-key">Imbalance</span><span class="spec-val">{imb.get("ratio_negative_to_positive", 0):.2f}:1</span></div>'
                f'<div class="spec-row"><span class="spec-key">Features</span><span class="spec-val">{len(model_res.get("feature_columns", []))} non-PII</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.warning(model_error or "Model audit unavailable.")

    st.divider()
    st.markdown('<div class="sec-head">Session artifact downloads</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-note">Exports are built on demand and cached in your session so page switching stays instant. '
        'The Customer Segments workbook preserves: CustomerID, Recency, Frequency, Monetary, Segment, ChurnProbability.</div>',
        unsafe_allow_html=True,
    )
    d1, d2, d3 = st.columns(3)
    with d1:
        if "_cache_xlsx" not in st.session_state:
            if st.button("Build Segments (.xlsx)", width="stretch"):
                st.session_state["_cache_xlsx"] = _segments_excel_bytes(rfm)
        if "_cache_xlsx" in st.session_state:
            st.download_button(
                "Download Segments (.xlsx)",
                st.session_state["_cache_xlsx"],
                "customer_segments.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )
    with d2:
        if "_cache_eda" not in st.session_state:
            if st.button("Build EDA Report (.json)", width="stretch"):
                st.session_state["_cache_eda"] = _eda_json_bytes(tx, snapshot)
        if "_cache_eda" in st.session_state:
            st.download_button(
                "Download EDA (.json)",
                st.session_state["_cache_eda"],
                "eda_results.json",
                "application/json",
                width="stretch",
            )
    with d3:
        if model_res:
            if "_cache_model" not in st.session_state:
                st.session_state["_cache_model"] = _model_json_bytes(model_res)
            st.download_button(
                "Download Model Report (.json)",
                st.session_state["_cache_model"],
                "churn_model_results.json",
                "application/json",
                width="stretch",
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
        _empty_state(
            "No accounts match the active filters",
            "Your sidebar filter combination returned zero rows. Reset filters to restore the full portfolio view.",
        )
        _, c_btn, _ = st.columns([1.4, 1, 1.4])
        with c_btn:
            st.button("Reset filters", type="primary", width="stretch", on_click=_reset_filters)
        return

    if len(filtered_rfm) == len(rfm):
        filtered_tx = tx
        filtered_cohort = cohort
    else:
        filtered_tx = tx[tx["customer_id"].isin(filtered_rfm["customer_id"])]
        filtered_cohort = _fast_cohort(filtered_tx)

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
