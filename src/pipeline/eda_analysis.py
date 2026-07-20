"""Executable EDA and statistical tests for the cleaned transaction source."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
from .data_quality import read_transactions, clean_transactions
from .rfm_analysis import customer_rfm

def run_eda(path, snapshot_date="2026-06-18"):
    transactions, cleaning = clean_transactions(read_transactions(path))
    rfm = customer_rfm(transactions, snapshot_date)
    transactions["month"] = pd.to_datetime(transactions["transaction_date"]).dt.to_period("M").astype(str)
    by_category = transactions.groupby("category", dropna=False)["order_amount"].agg(["count", "sum", "mean"]).reset_index()
    monthly = transactions.groupby("month").agg(revenue=("order_amount", "sum"), orders=("transaction_id", "nunique")).reset_index()
    high = rfm.loc[rfm["Frequency"] >= 2, "Monetary"]
    low = rfm.loc[rfm["Frequency"] == 1, "Monetary"]
    ttest = stats.ttest_ind(high, low, equal_var=False)
    groups = [group["Monetary"].to_numpy() for _, group in rfm.groupby("Segment") if len(group) >= 2]
    anova = stats.f_oneway(*groups) if len(groups) >= 2 else None
    contingency = pd.crosstab(transactions["category"], transactions["item_count"] >= transactions["item_count"].median())
    chi = stats.chi2_contingency(contingency) if contingency.shape[0] > 1 and contingency.shape[1] > 1 else None
    churned = rfm["ChurnEvent"].sum()
    n = len(rfm)
    proportion = churned / n if n else 0
    margin = 1.96 * np.sqrt(proportion * (1 - proportion) / n) if n else 0
    return {
        "cleaning": cleaning,
        "shape": {"transactions": int(len(transactions)), "customers": int(len(rfm))},
        "descriptive": transactions[["order_amount", "item_count"]].describe().to_dict(),
        "category_summary": by_category.to_dict("records"),
        "monthly_summary": monthly.to_dict("records"),
        "welch_ttest": {"statistic": float(ttest.statistic), "pvalue": float(ttest.pvalue),
                        "groups": {"repeat": int(len(high)), "one_time": int(len(low))}},
        "anova": None if anova is None else {"statistic": float(anova.statistic), "pvalue": float(anova.pvalue)},
        "chi_square": None if chi is None else {"statistic": float(chi[0]), "pvalue": float(chi[1])},
        "churn_rate_ci_95": {"estimate": float(proportion), "lower": float(max(0, proportion-margin)),
                             "upper": float(min(1, proportion+margin)), "n": n, "churned": int(churned)},
    }

def main():
    root = Path(__file__).resolve().parents[2]
    result = run_eda(root / "data" / "cleaned_transactions.xlsx")
    target = root / "data" / "eda_results.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
