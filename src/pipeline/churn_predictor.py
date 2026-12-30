#!/usr/bin/env python
"""Reproducible Logistic Regression baseline and XGBoost churn model."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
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
from .rfm_analysis import customer_rfm, classify_risk_tier_series, DEFAULT_SNAPSHOT

RANDOM_STATE = 42
FEATURE_COLUMNS = [
    "Recency",
    "Frequency",
    "Monetary",
    "avg_order_value",
    "purchase_interval_avg",
    "R_score",
    "F_score",
    "M_score",
]
LEAKAGE_NOTE = (
    "V1 churn label uses frequency >= 2 AND recency >= 90 while behavioral RFM "
    "features include Recency and Frequency. Metrics demonstrate pipeline correctness "
    "and reproducibility, not forward-looking production forecasting. A production "
    "model should separate an earlier observation window from a future outcome window."
)


def compute_purchase_intervals(transactions: pd.DataFrame) -> pd.Series:
    """Average days between consecutive purchases per customer (0.0 for single-order)."""
    tx, _ = clean_transactions(transactions)
    ordered = tx.sort_values(["customer_id", "transaction_date"])
    gaps = ordered.groupby("customer_id")["transaction_date"].diff().dt.total_seconds() / 86400.0
    return gaps.groupby(ordered["customer_id"]).mean().fillna(0.0).rename("purchase_interval_avg")


def build_feature_matrix(rfm: pd.DataFrame, transactions: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build non-PII behavioral feature matrix matching FEATURE_COLUMNS."""
    features = rfm[["customer_id", "Recency", "Frequency", "Monetary", "R_score", "F_score", "M_score"]].copy()
    features["avg_order_value"] = (
        features["Monetary"] / features["Frequency"].replace(0, np.nan)
    ).fillna(0.0)
    if transactions is not None:
        intervals = compute_purchase_intervals(transactions)
        features = features.merge(intervals, on="customer_id", how="left")
        features["purchase_interval_avg"] = features["purchase_interval_avg"].fillna(0.0)
    else:
        features["purchase_interval_avg"] = 0.0
    return features[["customer_id", *FEATURE_COLUMNS]]


def build_features(transactions: pd.DataFrame, snapshot_date=DEFAULT_SNAPSHOT) -> pd.DataFrame:
    rfm = customer_rfm(transactions, snapshot_date)
    # Only behavioral features are used. RFM values are calculated from transactions, not PII.
    features = build_feature_matrix(rfm, transactions)
    features["churn"] = rfm["ChurnEvent"].values
    return features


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


def train_models(transactions: pd.DataFrame, snapshot_date=DEFAULT_SNAPSHOT, threshold=None) -> dict:
    features = build_features(transactions, snapshot_date)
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
        "feature_columns": list(FEATURE_COLUMNS),
        "threshold": float(threshold),
        "threshold_source": threshold_source,
        "split": {
            "test_size": 0.2,
            "random_state": RANDOM_STATE,
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
        },
        "leakage_note": LEAKAGE_NOTE,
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
    """Return SHAP values with a model-agnostic fallback for XGBoost version differences."""
    import shap
    feature_names = list(x_sample.columns)
    transformer = model[:-1]
    estimator = model.named_steps["model"]
    transformed = transformer.transform(x_sample)
    try:
        values = shap.TreeExplainer(estimator)(transformed).values
    except (ValueError, TypeError):
        background = transformed[:min(50, len(transformed))]
        explain = shap.Explainer(lambda vals: estimator.predict_proba(vals)[:, 1], background)
        values = explain(transformed).values
    if values.ndim == 3:
        values = values[:, :, 1]
    importance = dict(
        sorted(zip(feature_names, abs(values).mean(axis=0)), key=lambda item: item[1], reverse=True)
    )
    return {
        "global_mean_abs": {key: float(value) for key, value in importance.items()},
        "local": values[0].tolist() if len(values) else [],
        "sample_rows": int(len(x_sample)),
    }


def attach_churn_probabilities(rfm, model, features):
    """Return RFM output with model probabilities and canonical risk tiers."""
    probabilities = model.predict_proba(features)[:, 1]
    output = rfm.copy()
    output["ChurnProbability"] = probabilities
    output["RiskTier"] = classify_risk_tier_series(output["ChurnProbability"])
    return output


def run_churn_pipeline(transactions, snapshot_date=DEFAULT_SNAPSHOT, db_writeback=False):
    """Train models, attach primary probabilities, and optionally write analytics outputs."""
    features = build_features(transactions, snapshot_date)
    result = train_models(transactions, snapshot_date)
    primary = result["models"].get("xgboost")
    if primary is None:
        raise RuntimeError("XGBoost primary model is required for the V1 pipeline")
    model_features = features[FEATURE_COLUMNS]
    output = attach_churn_probabilities(customer_rfm(transactions, snapshot_date), primary, model_features)
    try:
        result["shap"] = shap_explanations(primary, model_features.head(min(200, len(model_features))))
    except Exception as exc:
        result["shap"] = {"error": str(exc), "global_mean_abs": {}, "local": []}
    if db_writeback:
        from src.database.analytics import write_customer_analytics
        result["writeback_rows"] = write_customer_analytics(output)
    result["customer_outputs"] = output
    return result
