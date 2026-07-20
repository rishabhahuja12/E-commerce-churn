#!/usr/bin/env python
"""Streamlit retention dashboard with a clearly labelled local fallback."""
from pathlib import Path
import pandas as pd
import streamlit as st
from src.pipeline.data_quality import read_transactions
from src.pipeline.rfm_analysis import customer_rfm, cohort_retention, kpis

ROOT = Path(__file__).resolve().parents[2]
st.set_page_config(page_title="Retention BI", page_icon=":bar_chart", layout="wide")

@st.cache_data
def load_data(uploaded=None):
    if uploaded is not None:
        return pd.read_excel(uploaded)
    cleaned = ROOT / "data" / "cleaned_transactions.xlsx"
    raw = ROOT / "data" / "raw_transactions.csv"
    if cleaned.exists():
        return read_transactions(cleaned)
    if raw.exists():
        return read_transactions(raw)
    return pd.DataFrame()

def main():
    st.title("E-Commerce Retention BI")
    st.caption("V1 analytics dashboard")
    uploaded = st.sidebar.file_uploader("Optional cleaned Excel workbook", type=["xlsx", "xls"])
    data = load_data(uploaded)
    if data.empty:
        st.error("No data found. Generate or upload cleaned transactions.")
        return
    st.info("Data source: local cleaned workbook/mock fallback. Configure DATABASE_URL for PostgreSQL-backed operation.")
    rfm = customer_rfm(data)
    metrics = kpis(rfm)
    cols = st.columns(5)
    cols[0].metric("Revenue", f"\${metrics['revenue']:,.0f}")
    cols[1].metric("AOV", f"\${metrics['aov']:,.2f}")
    cols[2].metric("Customers", f"{metrics['customers']:,}")
    cols[3].metric("Churn rate", f"{metrics['churn_rate']:.1%}")
    cols[4].metric("Revenue at risk", f"\${metrics['revenue_at_risk']:,.0f}")
    st.subheader("Customer segments")
    segments = st.multiselect("Segments", sorted(rfm["Segment"].unique()), default=sorted(rfm["Segment"].unique()))
    filtered = rfm[rfm["Segment"].isin(segments)]
    st.bar_chart(filtered["Segment"].value_counts())
    display = filtered[["customer_id", "Recency", "Frequency", "Monetary", "Segment", "RiskTier"]]
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.download_button("Download segments", display.to_csv(index=False).encode("utf-8"), "customer_segments.csv", "text/csv")
    st.subheader("Cohort retention")
    st.dataframe(cohort_retention(data), use_container_width=True, hide_index=True)

if __name__ == "__main__":
    main()
