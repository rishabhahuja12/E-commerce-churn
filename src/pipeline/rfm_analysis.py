#!/usr/bin/env python
"""Canonical Pandas RFM, cohort, KPI, and Excel export pipeline."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from .data_quality import read_transactions, clean_transactions

DEFAULT_SNAPSHOT = pd.Timestamp("2026-06-18")
SEGMENT_ORDER = ["Champions", "Loyal Customers", "Promising / New", "Needs Attention",
                 "Can't Lose Them", "At Risk", "Hibernating / Lost"]


def classify_risk_tier(probability: float) -> str:
    """Assign canonical risk tier from docs/09-metrics-catalog.md."""
    prob = float(probability)
    if prob < 0.33:
        return "Low"
    if prob <= 0.66:
        return "Medium"
    return "High"


def classify_risk_tier_series(probabilities: pd.Series) -> pd.Series:
    """Vectorized canonical risk tier assignment: Low <0.33, Medium 0.33-0.66, High >0.66."""
    return probabilities.apply(classify_risk_tier)


def customer_rfm(transactions: pd.DataFrame, snapshot_date: str | pd.Timestamp = DEFAULT_SNAPSHOT) -> pd.DataFrame:
    tx, _ = clean_transactions(transactions)
    snap = pd.Timestamp(snapshot_date)
    grouped = tx.groupby("customer_id", as_index=False).agg(
        last_transaction=("transaction_date", "max"),
        frequency=("transaction_id", "nunique"),
        monetary=("order_amount", "sum"),
    )
    grouped["recency"] = (snap - pd.to_datetime(grouped["last_transaction"])).dt.days.clip(lower=0)
    grouped = grouped.rename(columns={"frequency": "Frequency", "monetary": "Monetary", "recency": "Recency"})
    grouped["R_score"] = _quintile(grouped["Recency"], ascending=False)
    grouped["F_score"] = _quintile(grouped["Frequency"], ascending=True)
    grouped["M_score"] = _quintile(grouped["Monetary"], ascending=True)
    grouped["RFM_Score"] = grouped[["R_score", "F_score", "M_score"]].astype(str).agg("".join, axis=1)
    grouped["Segment"] = grouped.apply(classify_segment, axis=1)
    grouped["ChurnEvent"] = ((grouped["Frequency"] >= 2) & (grouped["Recency"] >= 90)).astype(int)
    grouped["RiskTier"] = "Low"
    grouped.loc[grouped["ChurnEvent"].eq(1), "RiskTier"] = "High"
    return grouped[["customer_id", "Recency", "Frequency", "Monetary", "R_score", "F_score", "M_score",
                    "RFM_Score", "Segment", "ChurnEvent", "RiskTier", "last_transaction"]].sort_values("customer_id").reset_index(drop=True)


def _quintile(values: pd.Series, ascending: bool) -> pd.Series:
    order = values.rank(method="first", ascending=ascending)
    return pd.qcut(order, 5, labels=[1, 2, 3, 4, 5], duplicates="drop").astype(int)


def classify_segment(row: pd.Series) -> str:
    r, f = int(row["R_score"]), int(row["F_score"])
    if r >= 4 and f >= 4: return "Champions"
    if r == 3 and f == 3: return "Needs Attention"
    if 3 <= r <= 5 and 3 <= f <= 5: return "Loyal Customers"
    if r >= 4 and f <= 2: return "Promising / New"
    if r <= 2 and f >= 4: return "Can't Lose Them"
    if r <= 2 and f == 3: return "At Risk"
    return "Hibernating / Lost"


def kpis(rfm: pd.DataFrame) -> dict[str, float]:
    revenue = float(rfm["Monetary"].sum())
    orders = int(rfm["Frequency"].sum())
    eligible = rfm["Frequency"] >= 2
    return {
        "revenue": revenue,
        "aov": revenue / orders if orders else 0.0,
        "ltv": revenue / len(rfm) if len(rfm) else 0.0,
        "churn_rate": float(rfm.loc[eligible, "ChurnEvent"].mean()) if eligible.any() else 0.0,
        "repeat_purchase_rate": float((rfm["Frequency"] > 1).mean()) if len(rfm) else 0.0,
        "revenue_at_risk": float(rfm.loc[rfm["Segment"].isin(["At Risk", "Can't Lose Them"]), "Monetary"].sum()),
        "customers": int(len(rfm)),
    }


def cohort_retention(transactions: pd.DataFrame) -> pd.DataFrame:
    tx, _ = clean_transactions(transactions)
    tx["transaction_date"] = pd.to_datetime(tx["transaction_date"])
    first = tx.groupby("customer_id")["transaction_date"].min().rename("first_purchase")
    tx = tx.join(first, on="customer_id")
    tx["cohort_month"] = tx["first_purchase"].dt.to_period("M").astype(str)
    tx["activity_month"] = tx["transaction_date"].dt.to_period("M").astype(str)
    cohort_period = pd.to_datetime(tx["cohort_month"] + "-01")
    activity_period = pd.to_datetime(tx["activity_month"] + "-01")
    tx["month_index"] = (activity_period.dt.year - cohort_period.dt.year) * 12 + activity_period.dt.month - cohort_period.dt.month
    counts = tx.groupby(["cohort_month", "month_index"])["customer_id"].nunique().reset_index(name="active_customers")
    sizes = tx.groupby("cohort_month")["customer_id"].nunique().rename("cohort_size")
    out = counts.join(sizes, on="cohort_month")
    out["retention_rate"] = out["active_customers"] / out["cohort_size"]
    return out.sort_values(["cohort_month", "month_index"]).reset_index(drop=True)


def run_rfm(input_path: str | Path, output_path: str | Path | None = None, snapshot_date=DEFAULT_SNAPSHOT) -> pd.DataFrame:
    rfm = customer_rfm(read_transactions(input_path), snapshot_date)
    if output_path:
        export_segments(rfm, output_path)
    return rfm


def export_segments(rfm: pd.DataFrame, output_path: str | Path) -> None:
    out = rfm.rename(columns={"customer_id": "CustomerID"}).copy()
    out["ChurnProbability"] = out.get("ChurnProbability", out["ChurnEvent"].astype(float))
    out = out.rename(columns={"Recency": "Recency", "Frequency": "Frequency", "Monetary": "Monetary", "Segment": "Segment"})
    columns = ["CustomerID", "Recency", "Frequency", "Monetary", "Segment", "ChurnProbability"]
    out[columns].to_excel(output_path, index=False, sheet_name="Customer Segments", engine="openpyxl")
