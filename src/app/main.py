#!/usr/bin/env python
"""Streamlit retention dashboard with PostgreSQL support and local fallback."""
from pathlib import Path
import os
import pandas as pd
import streamlit as st
from src.database.analytics import load_cohorts_from_postgres, load_rfm_from_postgres
from src.pipeline.data_quality import read_transactions
from src.pipeline.rfm_analysis import customer_rfm, cohort_retention, kpis

ROOT = Path(__file__).resolve().parents[2]
st.set_page_config(page_title="Retention BI", page_icon=":bar_chart", layout="wide")

@st.cache_data
def load_local_data():
    cleaned = ROOT / "data" / "cleaned_transactions.xlsx"
    raw = ROOT / "data" / "raw_transactions.csv"
    if cleaned.exists():
        return read_transactions(cleaned)
    if raw.exists():
        return read_transactions(raw)
    return pd.DataFrame()

def normalize_db_rfm(frame):
    return frame.rename(columns={
        "recency": "Recency", "frequency": "Frequency", "monetary": "Monetary",
        "rfm_score": "RFM_Score", "rfm_segment": "Segment",
        "churn_event": "ChurnEvent",
    }).assign(
        RiskTier=lambda df: df["ChurnEvent"].map({True: "High", False: "Low"}).fillna("Low")
    )

def load_dashboard():
    if os.getenv("DATABASE_URL"):
        try:
            rfm = normalize_db_rfm(load_rfm_from_postgres("2026-06-18"))
            cohort = load_cohorts_from_postgres()
            return rfm, cohort, "PostgreSQL"
        except Exception as exc:
            st.sidebar.warning("PostgreSQL unavailable; using local fallback.")
            st.sidebar.caption(str(exc))
    transactions = load_local_data()
    if transactions.empty:
        return pd.DataFrame(), pd.DataFrame(), "Unavailable"
    return customer_rfm(transactions), cohort_retention(transactions), "Local cleaned workbook"

def main():
    st.title("E-Commerce Retention BI")
    st.caption("V1 customer segmentation and churn-risk dashboard")
    uploaded = st.sidebar.file_uploader("Optional cleaned Excel workbook", type=["xlsx", "xls"])
    if uploaded is not None:
        transactions = pd.read_excel(uploaded)
        rfm, cohort, source = customer_rfm(transactions), cohort_retention(transactions), "Uploaded workbook"
    else:
        rfm, cohort, source = load_dashboard()
    if rfm.empty:
        st.error("No analytics data found. Generate or upload cleaned transactions.")
        return
    st.sidebar.success("Source: " + source)
    metrics = kpis(rfm)
    cols = st.columns(5)
    cols[0].metric("Revenue", "$" + format(metrics["revenue"], ",.0f"))
    cols[1].metric("AOV", "$" + format(metrics["aov"], ",.2f"))
    cols[2].metric("Customers", format(metrics["customers"], ","))
    cols[3].metric("Churn rate", format(metrics["churn_rate"], ".1%"))
    cols[4].metric("Revenue at risk", "$" + format(metrics["revenue_at_risk"], ",.0f"))
    st.subheader("Customer segments")
    segments = st.multiselect("Segments", sorted(rfm["Segment"].unique()), default=sorted(rfm["Segment"].unique()))
    filtered = rfm[rfm["Segment"].isin(segments)]
    st.bar_chart(filtered["Segment"].value_counts())
    columns = ["customer_id", "Recency", "Frequency", "Monetary", "Segment", "RiskTier"]
    display = filtered[[column for column in columns if column in filtered.columns]]
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.download_button("Download segments", display.to_csv(index=False).encode("utf-8"), "customer_segments.csv", "text/csv")
    st.subheader("Cohort retention")
    st.dataframe(cohort, use_container_width=True, hide_index=True)

if __name__ == "__main__":
    main()
