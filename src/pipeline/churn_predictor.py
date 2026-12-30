#!/usr/bin/env python
"""Leak-free temporal Logistic Regression baseline and XGBoost churn model (V1.1).

Follows docs/09-metrics-catalog.md and docs/07-churn-model.md:
  - Observation window: transactions <= (snapshot_date - horizon_days)
  - Eligible cohort: repeat buyers observed with Frequency >= 2 in the observation window
  - Outcome window: (cutoff_date, snapshot_date] — y = 1 if zero orders in future window
  - Current scoring: applies trained model to full-history features as of snapshot_date
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data_quality import clean_transactions
from .rfm_analysis import DEFAULT_SNAPSHOT, classify_risk_tier_series, customer_rfm

RANDOM_STATE = 42
DEFAULT_HORIZON_DAYS = 90
MIN_ELIGIBLE_FREQUENCY = 2

FEATURE_COLUMNS = [
    "Recency",
    "Frequency",
    "Monetary",
    "avg_order_value",
    "purchase_interval_avg",
    "tenure_days",
    "order_rate_per_month",
    "category_count",
    "R_score",
    "F_score",
    "M_score",
]

TEMPORAL_NOTE = (
    "Leak-free temporal split: all behavioral features come strictly from the observation "
    "window (<= cutoff date), and churn outcomes are observed strictly in the subsequent "
    "future horizon window (zero future information in features). Predictions are generated "
    "on synthetic data for analytics validation, not live retailer causality."
)

FALLBACK_NOTE = (
    "Dataset history was too short for a temporal observation/outcome split with both "
    "classes, so the model fell back to the V1 snapshot rule (frequency >= 2 AND recency >= 90). "
    "Treat fallback metrics as a pipeline demonstration only."
)


def compute_purchase_intervals(transactions: pd.DataFrame) -> pd.Series:
    """Average days between consecutive purchases per customer (0.0 for single-order)."""
    ordered = transactions.sort_values(["customer_id", "transaction_date"])
    gaps = ordered.groupby("customer_id")["transaction_date"].diff().dt.total_seconds() / 86400.0
    return gaps.groupby(ordered["customer_id"]).mean().fillna(0.0).rename("purchase_interval_avg")


def build_snapshot_features(
    transactions: pd.DataFrame,
    cutoff_date: str | pd.Timestamp = DEFAULT_SNAPSHOT,
) -> pd.DataFrame:
    """Compute all 11 non-PII behavioral features strictly using orders <= cutoff_date."""
    tx, _ = clean_transactions(transactions)
    cutoff = pd.Timestamp(cutoff_date)
    window = tx[tx["transaction_date"] <= cutoff].copy()
    if window.empty:
        return pd.DataFrame(columns=["customer_id", *FEATURE_COLUMNS])

    rfm = customer_rfm(window, cutoff)
    first_tx = window.groupby("customer_id")["transaction_date"].min().rename("first_transaction")
    cat_cnt = window.groupby("customer_id")["category"].nunique().rename("category_count")
    intervals = compute_purchase_intervals(window)

    features = rfm[["customer_id", "Recency", "Frequency", "Monetary", "R_score", "F_score", "M_score"]].copy()
    features = features.merge(first_tx, on="customer_id", how="left")
    features = features.merge(cat_cnt, on="customer_id", how="left")
    features = features.merge(intervals, on="customer_id", how="left")

    features["avg_order_value"] = (
        features["Monetary"] / features["Frequency"].replace(0, np.nan)
    ).fillna(0.0)
    features["purchase_interval_avg"] = features["purchase_interval_avg"].fillna(0.0)
    features["tenure_days"] = (
        (cutoff - pd.to_datetime(features["first_transaction"])).dt.days.clip(lower=0).astype(float)
    )
    features["order_rate_per_month"] = (
        features["Frequency"] / np.maximum(features["tenure_days"] / 30.0, 1.0)
    )
    features["category_count"] = features["category_count"].fillna(1).astype(float)
    return features[["customer_id", *FEATURE_COLUMNS]].sort_values("customer_id").reset_index(drop=True)


def build_feature_matrix(
    rfm: pd.DataFrame,
    transactions: pd.DataFrame | None = None,
    snapshot_date: str | pd.Timestamp = DEFAULT_SNAPSHOT,
) -> pd.DataFrame:
    """Build non-PII behavioral feature matrix matching FEATURE_COLUMNS aligned to rfm."""
    if transactions is not None:
        snap_feats = build_snapshot_features(transactions, snapshot_date)
        aligned = rfm[["customer_id"]].merge(snap_feats, on="customer_id", how="left")
        return aligned[["customer_id", *FEATURE_COLUMNS]].fillna(0.0)

    features = rfm[["customer_id", "Recency", "Frequency", "Monetary", "R_score", "F_score", "M_score"]].copy()
    features["avg_order_value"] = (
        features["Monetary"] / features["Frequency"].replace(0, np.nan)
    ).fillna(0.0)
    features["purchase_interval_avg"] = 0.0
    features["tenure_days"] = features["Recency"].astype(float)
    features["order_rate_per_month"] = features["Frequency"].astype(float)
    features["category_count"] = 1.0
    return features[["customer_id", *FEATURE_COLUMNS]]


def build_temporal_dataset(
    transactions: pd.DataFrame,
    snapshot_date: str | pd.Timestamp = DEFAULT_SNAPSHOT,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    min_frequency: int = MIN_ELIGIBLE_FREQUENCY,
) -> tuple[pd.DataFrame, dict]:
    """Build leak-free observation-window features and future-window churn outcome."""
    tx, _ = clean_transactions(transactions)
    snap = pd.Timestamp(snapshot_date)
    cutoff = snap - pd.Timedelta(days=horizon_days)

    obs_features = build_snapshot_features(tx, cutoff)
    if obs_features.empty:
        return pd.DataFrame(columns=["customer_id", *FEATURE_COLUMNS, "churn"]), {
            "mode": "temporal_forward",
            "cutoff_date": cutoff.strftime("%Y-%m-%d"),
            "snapshot_date": snap.strftime("%Y-%m-%d"),
            "horizon_days": int(horizon_days),
            "min_frequency": int(min_frequency),
            "eligible_customers": 0,
        }

    future_tx = tx[(tx["transaction_date"] > cutoff) & (tx["transaction_date"] <= snap)]
    future_buyers = set(future_tx["customer_id"].unique())

    eligible = obs_features[obs_features["Frequency"] >= min_frequency].copy().reset_index(drop=True)
    eligible["churn"] = (~eligible["customer_id"].isin(future_buyers)).astype(int)

    meta = {
        "mode": "temporal_forward",
        "cutoff_date": cutoff.strftime("%Y-%m-%d"),
        "snapshot_date": snap.strftime("%Y-%m-%d"),
        "horizon_days": int(horizon_days),
        "min_frequency": int(min_frequency),
        "eligible_customers": int(len(eligible)),
        "note": TEMPORAL_NOTE,
    }
    return eligible, meta


def build_features(
    transactions: pd.DataFrame,
    snapshot_date: str | pd.Timestamp = DEFAULT_SNAPSHOT,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
) -> pd.DataFrame:
    """Return the temporal training dataset when viable, else fallback snapshot labels."""
    dataset, _ = build_temporal_dataset(transactions, snapshot_date, horizon_days)
    if len(dataset) >= 20 and dataset["churn"].nunique() == 2 and dataset["churn"].value_counts().min() >= 5:
        return dataset

    snap_feats = build_snapshot_features(transactions, snapshot_date)
    rfm = customer_rfm(transactions, snapshot_date)
    merged = snap_feats.merge(rfm[["customer_id", "ChurnEvent"]], on="customer_id", how="inner")
    return merged.rename(columns={"ChurnEvent": "churn"})


def _pipeline(model) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", model),
    ])


def evaluate(model, x_test, y_test, threshold=0.5) -> dict:
    prob = model.predict_proba(x_test)[:, 1]
    pred = (prob >= threshold).astype(int)
    pr_prec, pr_rec, _ = precision_recall_curve(y_test, prob)
    return {
        "roc_auc": float(roc_auc_score(y_test, prob)),
        "average_precision": float(average_precision_score(y_test, prob)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "precision_recall_curve": {
            "precision": pr_prec.tolist(),
            "recall": pr_rec.tolist(),
        },
    }


def select_business_threshold(y_true, probabilities, minimum_recall=0.80):
    """Choose the highest-precision threshold that preserves minimum recall."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    candidates = [
        (float(p), float(r), float(t))
        for p, r, t in zip(precision[:-1], recall[:-1], thresholds)
        if r >= minimum_recall
    ]
    if not candidates:
        return 0.5
    return max(candidates, key=lambda item: (item[0], item[2]))[2]


def train_models(
    transactions: pd.DataFrame,
    snapshot_date: str | pd.Timestamp = DEFAULT_SNAPSHOT,
    threshold: float | None = None,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
) -> dict:
    dataset, window_meta = build_temporal_dataset(transactions, snapshot_date, horizon_days)
    if len(dataset) >= 20 and dataset["churn"].nunique() == 2 and dataset["churn"].value_counts().min() >= 5:
        features = dataset
        training_mode = "temporal_forward"
        note = TEMPORAL_NOTE
    else:
        snap_feats = build_snapshot_features(transactions, snapshot_date)
        rfm = customer_rfm(transactions, snapshot_date)
        features = snap_feats.merge(rfm[["customer_id", "ChurnEvent"]], on="customer_id", how="inner")
        features = features.rename(columns={"ChurnEvent": "churn"})
        training_mode = "snapshot_fallback_demo"
        note = FALLBACK_NOTE
        window_meta = {
            "mode": training_mode,
            "cutoff_date": pd.Timestamp(snapshot_date).strftime("%Y-%m-%d"),
            "snapshot_date": pd.Timestamp(snapshot_date).strftime("%Y-%m-%d"),
            "horizon_days": int(horizon_days),
            "min_frequency": MIN_ELIGIBLE_FREQUENCY,
            "eligible_customers": int(len(features)),
            "note": FALLBACK_NOTE,
        }

    x = features[FEATURE_COLUMNS]
    y = features["churn"]
    imbalance = {
        "positive": int(y.sum()),
        "negative": int((1 - y).sum()),
        "ratio_negative_to_positive": float((1 - y).sum() / max(1, y.sum())),
    }
    if y.nunique() < 2:
        raise ValueError("Cannot train churn model: dataset contains only one churn class.")

    stratify = y if y.value_counts().min() >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify
    )
    baseline = _pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE))
    baseline.fit(x_train, y_train)

    # Select threshold strictly from out-of-fold training predictions (never y_test).
    min_class_train = int(y_train.value_counts().min()) if y_train.nunique() == 2 else 0
    cv_splits = min(5, min_class_train)
    threshold_source = "explicit"
    baseline_cv_auc = None
    if cv_splits >= 2:
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
        if threshold is None:
            oof_probs = cross_val_predict(
                _pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
                x_train,
                y_train,
                cv=cv,
                method="predict_proba",
            )[:, 1]
            threshold = select_business_threshold(y_train, oof_probs)
            threshold_source = f"{cv_splits}-fold_oof_train_baseline"
        cv_scores = cross_val_score(
            _pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
            x_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
        )
        baseline_cv_auc = {
            "mean": float(cv_scores.mean()),
            "std": float(cv_scores.std()),
            "folds": int(cv_splits),
        }
    elif threshold is None:
        threshold = 0.5
        threshold_source = "default_fallback"

    baseline_metrics = evaluate(baseline, x_test, y_test, threshold)
    baseline_metrics["cv_roc_auc"] = baseline_cv_auc
    result = {
        "training_mode": training_mode,
        "window": window_meta,
        "feature_columns": list(FEATURE_COLUMNS),
        "threshold": float(threshold),
        "threshold_source": threshold_source,
        "split": {
            "test_size": 0.2,
            "random_state": RANDOM_STATE,
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
        },
        "leakage_note": note,
        "imbalance": imbalance,
        "baseline": baseline_metrics,
    }
    try:
        from xgboost import XGBClassifier
        scale_pos_weight = max(1.0, imbalance["negative"] / max(1, imbalance["positive"]))
        xgb_kwargs = dict(
            n_estimators=160,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.5,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
            scale_pos_weight=scale_pos_weight,
        )
        primary = _pipeline(XGBClassifier(**xgb_kwargs))
        primary.fit(x_train, y_train)
        xgb_metrics = evaluate(primary, x_test, y_test, threshold)
        if cv_splits >= 2:
            cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
            xgb_cv_scores = cross_val_score(
                _pipeline(XGBClassifier(**xgb_kwargs)),
                x_train,
                y_train,
                cv=cv,
                scoring="roc_auc",
            )
            xgb_metrics["cv_roc_auc"] = {
                "mean": float(xgb_cv_scores.mean()),
                "std": float(xgb_cv_scores.std()),
                "folds": int(cv_splits),
            }
        else:
            xgb_metrics["cv_roc_auc"] = None
        result["xgboost"] = xgb_metrics
        result["models"] = {"baseline": baseline, "xgboost": primary}
        result["test_ids"] = features.iloc[x_test.index]["customer_id"].tolist()
        return result
    except ImportError:
        result["xgboost"] = {"error": "xgboost is not installed"}
        result["models"] = {"baseline": baseline}
        return result


def save_report(result: dict, path: str | Path) -> None:
    serializable = {k: v for k, v in result.items() if k not in {"models", "customer_outputs"}}
    Path(path).write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def shap_explanations(model, x_sample):
    """Return exact TreeSHAP attributions (fast native XGBoost C++ path when SHAP hits v3 base_score bug)."""
    feature_names = list(x_sample.columns)
    transformer = model[:-1]
    estimator = model.named_steps["model"]
    transformed = transformer.transform(x_sample)
    method = "shap_tree_explainer"
    values = None
    try:
        import shap
        values = shap.TreeExplainer(estimator)(transformed).values
    except (ValueError, TypeError, ImportError):
        # XGBoost 3.x stores base_score as bracketed string '[0.499]' which breaks SHAP 0.49 TreeExplainer.
        # Native XGBoost pred_contribs=True computes the exact same C++ TreeSHAP values ~100x faster.
        if hasattr(estimator, "get_booster"):
            import xgboost as xgb
            dmat = xgb.DMatrix(transformed, feature_names=feature_names)
            contribs = estimator.get_booster().predict(dmat, pred_contribs=True)
            values = contribs[:, :-1]  # drop final bias column
            method = "xgboost_native_treeshap"
        else:
            import shap
            background = transformed[:min(50, len(transformed))]
            explain = shap.Explainer(lambda vals: estimator.predict_proba(vals)[:, 1], background)
            values = explain(transformed).values
            method = "shap_model_agnostic"
    if values.ndim == 3:
        values = values[:, :, 1]
    importance = dict(
        sorted(zip(feature_names, np.abs(values).mean(axis=0)), key=lambda item: item[1], reverse=True)
    )
    return {
        "global_mean_abs": {key: float(value) for key, value in importance.items()},
        "local": values[0].tolist() if len(values) else [],
        "sample_rows": int(len(x_sample)),
        "method": method,
    }


def attach_churn_probabilities(rfm, model, features):
    """Return RFM output with model probabilities and canonical risk tiers."""
    probabilities = model.predict_proba(features)[:, 1]
    output = rfm.copy()
    output["ChurnProbability"] = probabilities
    output["RiskTier"] = classify_risk_tier_series(output["ChurnProbability"])
    output["ModelEligible"] = output["Frequency"] >= MIN_ELIGIBLE_FREQUENCY
    return output


def run_churn_pipeline(transactions, snapshot_date=DEFAULT_SNAPSHOT, db_writeback=False, horizon_days=DEFAULT_HORIZON_DAYS):
    """Train temporal churn model, score current customers, and optionally write to DB."""
    result = train_models(transactions, snapshot_date, horizon_days=horizon_days)
    primary = result["models"].get("xgboost")
    if primary is None:
        raise RuntimeError("XGBoost primary model is required for the V1 pipeline")
    rfm = customer_rfm(transactions, snapshot_date)
    scoring_features = build_feature_matrix(rfm, transactions, snapshot_date)[FEATURE_COLUMNS]
    output = attach_churn_probabilities(rfm, primary, scoring_features)
    try:
        result["shap"] = shap_explanations(primary, scoring_features)
    except Exception as exc:
        result["shap"] = {"error": str(exc), "global_mean_abs": {}, "local": []}
    if db_writeback:
        from src.database.analytics import write_customer_analytics
        result["writeback_rows"] = write_customer_analytics(output)
    result["customer_outputs"] = output
    return result
