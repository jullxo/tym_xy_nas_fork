"""Reusable modelling helpers shared by `notebooks/sandbox.ipynb` and `src/02_train_model.py`.

Training-side code only — `src/03_batch_inference.py` must NOT import this module (it loads the
model purely from the MLflow Registry).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common.feature_engineering import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
    TIMESTAMP_COL,
)

RETENTION_SAVINGS_EUR = 13_000.0  # 15,000 replacement cost avoided - 2,000 intervention cost
INTERVENTION_COST_EUR = 2_000.0
THRESHOLD_GRID = np.round(np.arange(0.02, 0.981, 0.01), 2)

LOGREG_PARAMS: dict = {"C": 0.5, "class_weight": "balanced", "max_iter": 2000}
LGBM_PARAMS: dict = {
    "n_estimators": 400,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "is_unbalance": True,
    "random_state": 42,
    "verbose": -1,
}


def business_profit(y_true, y_pred) -> float:
    """Business Profit (EUR) = TP * 13,000 - FP * 2,000."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tp * RETENTION_SAVINGS_EUR - fp * INTERVENTION_COST_EUR)


def best_profit_threshold(y_true, proba) -> tuple[float, float]:
    """Return the (threshold, profit) pair maximizing business profit over a fixed grid."""
    y_true = np.asarray(y_true)
    best_t, best_p = 0.5, -np.inf
    for t in THRESHOLD_GRID:
        p = business_profit(y_true, (proba >= t).astype(int))
        if p > best_p:
            best_t, best_p = float(t), p
    return best_t, float(best_p)


def evaluate(y_true, proba, threshold: float) -> dict[str, float]:
    """Compute validation metrics at a given decision threshold."""
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "business_profit_eur": business_profit(y_true, y_pred),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "decision_threshold": float(threshold),
        "flagged_rate": float(y_pred.mean()),
    }


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Median-impute numerics (robust to the T2 eNPS NULL bug) and one-hot categoricals."""
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )


def build_pipeline(model_family: str, params: dict | None = None) -> Pipeline:
    """Create an unfitted sklearn Pipeline for `logreg` or `lightgbm`."""
    if model_family == "logreg":
        clf = LogisticRegression(**{**LOGREG_PARAMS, **(params or {})})
        return Pipeline([("prep", build_preprocessor(scale_numeric=True)), ("clf", clf)])
    if model_family == "lightgbm":
        from lightgbm import LGBMClassifier

        clf = LGBMClassifier(**{**LGBM_PARAMS, **(params or {})})
        return Pipeline([("prep", build_preprocessor(scale_numeric=False)), ("clf", clf)])
    raise ValueError(f"Unknown model family: {model_family}")


def default_params(model_family: str) -> dict:
    return dict(LOGREG_PARAMS if model_family == "logreg" else LGBM_PARAMS)


def feature_importance(pipeline: Pipeline) -> pd.Series:
    """Absolute LR coefficients or LightGBM gain importance, indexed by transformed name."""
    names = pipeline.named_steps["prep"].get_feature_names_out()
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "coef_"):
        values = np.abs(clf.coef_.ravel())
    else:
        values = clf.booster_.feature_importance(importance_type="gain")
    return pd.Series(values, index=names).sort_values(ascending=False)


def plot_feature_importance(importance: pd.Series, title: str, top_n: int = 20):
    """Return a horizontal-bar Matplotlib figure for the top-N features."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(top) + 1.2))
    ax.barh(top.index, top.values, color="#3b6ea8")
    ax.set_title(title)
    ax.set_xlabel("importance")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


@dataclass
class TemporalSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    cutoff: pd.Timestamp


def temporal_split(df: pd.DataFrame, cutoff_date: str, embargo_days: int = 0) -> TemporalSplit:
    """Strict chronological split: train < cutoff (minus optional embargo), val >= cutoff."""
    cutoff = pd.Timestamp(cutoff_date, tz="UTC")
    train_end = cutoff - pd.Timedelta(days=embargo_days)
    ts = df[TIMESTAMP_COL]
    train = df[ts < train_end].copy()
    val = df[ts >= cutoff].copy()
    if train.empty or val.empty:
        raise ValueError(f"Empty temporal split for cutoff {cutoff_date}")
    if train[TIMESTAMP_COL].max() >= val[TIMESTAMP_COL].min():
        raise AssertionError("Temporal split overlap detected")
    return TemporalSplit(train=train, val=val, cutoff=cutoff)


def split_summary(split: TemporalSplit) -> dict[str, float]:
    def _stats(part: pd.DataFrame, prefix: str) -> dict[str, float]:
        pos = part[TARGET_COL] == 1
        return {
            f"{prefix}_rows": float(len(part)),
            f"{prefix}_positives": float(pos.sum()),
            f"{prefix}_positive_rate": float(pos.mean()),
            f"{prefix}_churned_employees": float(part.loc[pos, "emp_id"].nunique()),
        }

    return {**_stats(split.train, "train"), **_stats(split.val, "val")}
