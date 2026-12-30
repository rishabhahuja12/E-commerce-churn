"""Executable EDA and statistical tests for the cleaned transaction source."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.proportion import proportion_confint
from .data_quality import read_transactions, clean_transactions
from .rfm_analysis import customer_rfm

def cohens_d(left, right):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if len(left) < 2 or len(right) < 2:
        return 0.0
    denom = len(left) + len(right) - 2
    if denom <= 0:
        return 0.0
    pooled_var = ((len(left) - 1) * left.var(ddof=1) + (len(right) - 1) * right.var(ddof=1)) / denom
    pooled = np.sqrt(pooled_var)
    return float((left.mean() - right.mean()) / pooled) if pooled > 0 else 0.0

def iqr_summary(series):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (series < lower) | (series > upper)
    return {"q1": float(q1), "q3": float(q3), "lower_bound": float(lower),
            "upper_bound": float(upper), "outlier_count": int(mask.sum())}

def run_eda_on_frame(frame: pd.DataFrame, snapshot_date="2026-06-18"):
    transactions, cleaning = clean_transactions(frame)
    rfm = customer_rfm(transactions, snapshot_date)
    transactions["month"] = pd.to_datetime(transactions["transaction_date"]).dt.to_period("M").astype(str)
    by_category = transactions.groupby("category", dropna=False)["order_amount"].agg(["count", "sum", "mean"]).reset_index()
    monthly = transactions.groupby("month").agg(revenue=("order_amount", "sum"), orders=("transaction_id", "nunique")).reset_index()
    high = rfm.loc[rfm["Frequency"] >= 2, "Monetary"]
    low = rfm.loc[rfm["Frequency"] == 1, "Monetary"]
    ttest = stats.ttest_ind(high, low, equal_var=False)
    groups_named = [(name, group["Monetary"].to_numpy()) for name, group in rfm.groupby("Segment") if len(group) >= 2]
    groups = [values for _, values in groups_named]
    anova = stats.f_oneway(*groups) if len(groups) >= 2 else None
    tukey_records = []
    if len(groups_named) >= 2:
        values = np.concatenate(groups)
        labels = np.concatenate([[name] * len(group) for name, group in groups_named])
        tukey = pairwise_tukeyhsd(values, labels)
        tukey_records = [{"group1": str(row[0]), "group2": str(row[1]), "mean_difference": float(row[2]),
                          "p_adjusted": float(row[3]), "lower": float(row[4]), "upper": float(row[5]),
                          "reject": bool(row[6])} for row in tukey.summary().data[1:]]
    contingency = pd.crosstab(transactions["category"], transactions["item_count"] >= transactions["item_count"].median())
    chi = stats.chi2_contingency(contingency) if contingency.shape[0] > 1 and contingency.shape[1] > 1 else None
    eligible = rfm[rfm["Frequency"] >= 2]
    churned_eligible = int(eligible["ChurnEvent"].sum()) if not eligible.empty else 0
    n_eligible = len(eligible)
    proportion = churned_eligible / n_eligible if n_eligible else 0.0
    if n_eligible:
        ci_lower, ci_upper = proportion_confint(churned_eligible, n_eligible, alpha=0.05, method="wilson")
    else:
        ci_lower, ci_upper = 0.0, 0.0
    if anova is not None and len(groups) >= 2:
        df_between = len(groups) - 1
        n_total = sum(len(values) for values in groups)
        df_within = n_total - len(groups)
        anova_eta_squared = float((anova.statistic * df_between) / (anova.statistic * df_between + df_within)) if df_within > 0 else 0.0
    else:
        anova_eta_squared = None
    corr_frame = rfm[["Recency", "Frequency", "Monetary"]].copy()
    corr_frame["avg_order_value"] = rfm["Monetary"] / rfm["Frequency"].replace(0, np.nan)
    return {
        "cleaning": cleaning,
        "shape": {"transactions": int(len(transactions)), "customers": int(len(rfm))},
        "descriptive": transactions[["order_amount", "item_count"]].describe().to_dict(),
        "skewness": {
            "order_amount": float(transactions["order_amount"].skew()),
            "item_count": float(transactions["item_count"].skew()),
        },
        "correlation_matrix": corr_frame.corr().round(4).to_dict(),
        "outliers": {"order_amount": iqr_summary(transactions["order_amount"]),
                     "item_count": iqr_summary(transactions["item_count"])},
        "category_summary": by_category.to_dict("records"),
        "monthly_summary": monthly.to_dict("records"),
        "welch_ttest": {"statistic": float(ttest.statistic), "pvalue": float(ttest.pvalue),
                        "cohens_d": cohens_d(high, low),
                        "groups": {"repeat": int(len(high)), "one_time": int(len(low))}},
        "anova": None if anova is None else {"statistic": float(anova.statistic), "pvalue": float(anova.pvalue),
                                             "eta_squared": anova_eta_squared, "group_count": len(groups)},
        "tukey_hsd": tukey_records,
        "chi_square": None if chi is None else {"statistic": float(chi[0]), "pvalue": float(chi[1]),
                                                "degrees_of_freedom": int(chi[2])},
        "churn_rate_ci_95": {"estimate": float(proportion), "lower": float(ci_lower),
                             "upper": float(ci_upper), "method": "wilson",
                             "n_eligible": n_eligible, "churned": churned_eligible,
                             "total_customers": len(rfm)},
    }

def run_eda(path, snapshot_date="2026-06-18"):
    return run_eda_on_frame(read_transactions(path), snapshot_date)


def main():
    root = Path(__file__).resolve().parents[2]
    result = run_eda(root / "data" / "cleaned_transactions.xlsx")
    target = root / "data" / "eda_results.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
