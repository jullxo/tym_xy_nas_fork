"""Milestone 2: Leak-free training via Feast, MLflow tracking & @champion promotion.

Flow:
1. Entity spine `(emp_id, event_timestamp, churned_within_30d)` from `T0`.
2. Point-in-time-correct features via `FeatureStore.get_historical_features(...)`.
3. Strict chronological split (`train < --cutoff-date <= validation`), never random.
4. Train two model families (Logistic Regression baseline, LightGBM challenger) as nested MLflow
   runs. The decision threshold is tuned for Business Profit on an *inner* calibration window
   (the last `--calibration-days` of the training period) so the validation set stays untouched.
5. Log params, feature list, `roc_auc`, `f1`, `business_profit_eur`, a feature-importance PNG and
   the model signature (`mlflow.models.infer_signature`).
6. Champion gate: the best family becomes the challenger and is compared with the current
   `models:/<name>@champion` *on the same validation window*. Only if it earns more Business
   Profit (ROC-AUC as tie-breaker) is it registered and the `@champion` alias moved.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import FixedThresholdClassifier

from src.common.config import Settings
from src.common.feast_utils import get_historical_features_chunked
from src.common.feature_engineering import (
    ENTITY_KEY,
    MODEL_FEATURES,
    TARGET_COL,
    TIMESTAMP_COL,
)
from src.common.modeling import (
    INTERVENTION_COST_EUR,
    RETENTION_SAVINGS_EUR,
    best_profit_threshold,
    build_pipeline,
    default_params,
    evaluate,
    feature_importance,
    plot_feature_importance,
    split_summary,
    temporal_split,
)

logger = logging.getLogger("train_model")

FEATURE_VIEW_NAME = "employee_churn_features"
MODEL_FAMILIES = ("logreg", "lightgbm")
PRIMARY_METRIC = "business_profit_eur"
TIEBREAK_METRIC = "roc_auc"

__all__ = ["RETENTION_SAVINGS_EUR", "INTERVENTION_COST_EUR", "run"]


def load_training_frame(entity_input: Path, feast_repo: Path) -> pd.DataFrame:
    """Labelled entity spine + Feast point-in-time historical features."""
    from feast import FeatureStore

    spine = pd.read_parquet(entity_input, columns=[ENTITY_KEY, TIMESTAMP_COL, TARGET_COL])
    spine[TIMESTAMP_COL] = pd.to_datetime(spine[TIMESTAMP_COL], utc=True)

    store = FeatureStore(repo_path=str(feast_repo))
    refs = [f"{FEATURE_VIEW_NAME}:{c}" for c in MODEL_FEATURES]
    df = get_historical_features_chunked(store, spine, refs)
    if len(df) != len(spine):
        raise AssertionError(f"PIT join changed row count: {len(spine)} -> {len(df)}")
    missing = df[MODEL_FEATURES].isna().all(axis=1).sum()
    if missing:
        raise AssertionError(f"{missing} entity rows got no features from Feast")
    for col in ("overtime_days_7d", "weekend_work_days_30d", "is_weekend_work"):
        df[col] = df[col].astype("int32")
    logger.info("Feast historical features: %s rows x %s features", f"{len(df):,}", len(refs))
    return df.sort_values([TIMESTAMP_COL, ENTITY_KEY]).reset_index(drop=True)


def _own_skops_types(model) -> list[str]:
    import skops.io as sio

    return sio.get_untrusted_types(data=sio.dumps(model))


def tune_threshold(family: str, train: pd.DataFrame, calibration_days: int) -> tuple[float, dict]:
    """Pick the profit-maximizing threshold on the last N days of the training window."""
    calib_start = train[TIMESTAMP_COL].max() - pd.Timedelta(days=calibration_days - 1)
    fit_part = train[train[TIMESTAMP_COL] < calib_start.normalize()]
    calib_part = train[train[TIMESTAMP_COL] >= calib_start.normalize()]
    info = {
        "calibration_rows": float(len(calib_part)),
        "calibration_positives": float(calib_part[TARGET_COL].sum()),
    }
    if fit_part[TARGET_COL].nunique() < 2 or calib_part[TARGET_COL].sum() == 0:
        logger.warning("[%s] calibration window unusable, falling back to threshold 0.5", family)
        return 0.5, info
    model = build_pipeline(family).fit(fit_part[MODEL_FEATURES], fit_part[TARGET_COL])
    proba = model.predict_proba(calib_part[MODEL_FEATURES])[:, 1]
    threshold, profit = best_profit_threshold(calib_part[TARGET_COL], proba)
    info["calibration_business_profit_eur"] = profit
    return threshold, info


def train_family(family: str, split, calibration_days: int, split_stats: dict) -> dict:
    """Train + evaluate one model family inside a nested MLflow run."""
    X_train, y_train = split.train[MODEL_FEATURES], split.train[TARGET_COL]
    X_val, y_val = split.val[MODEL_FEATURES], split.val[TARGET_COL]

    with mlflow.start_run(run_name=f"{family}", nested=True) as run:
        threshold, calib_info = tune_threshold(family, split.train, calibration_days)
        pipeline = build_pipeline(family).fit(X_train, y_train)
        model = FixedThresholdClassifier(
            FrozenEstimator(pipeline), threshold=threshold, response_method="predict_proba"
        ).fit(X_train, y_train)

        proba = model.predict_proba(X_val)[:, 1]
        metrics = evaluate(y_val, proba, threshold)
        _, oracle_profit = best_profit_threshold(y_val, proba)

        mlflow.set_tags({"model_family": family, "stage": "candidate"})
        mlflow.log_params({f"clf__{k}": v for k, v in default_params(family).items()})
        mlflow.log_params(
            {
                "model_family": family,
                "cutoff_date": split.cutoff.date().isoformat(),
                "calibration_days": calibration_days,
                "decision_threshold": threshold,
                "n_features": len(MODEL_FEATURES),
                "features": ",".join(MODEL_FEATURES),
                "imputer": "median (numeric) / most_frequent (categorical)",
            }
        )
        mlflow.log_dict({"features": MODEL_FEATURES}, "features.json")
        mlflow.log_metrics({**metrics, **calib_info, **split_stats})
        mlflow.log_metric("val_oracle_business_profit_eur", oracle_profit)

        importance = feature_importance(pipeline)
        fig = plot_feature_importance(importance, f"{family} — feature importance")
        mlflow.log_figure(fig, "feature_importance.png")
        mlflow.log_dict(importance.round(6).to_dict(), "feature_importance.json")

        signature = infer_signature(
            X_val.head(1000), pd.Series(model.predict(X_val.head(1000)), name="prediction")
        )
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=X_val.head(5),
            # MLflow 3 serializes sklearn with secure `skops`; we explicitly trust only the
            # types that our own freshly trained pipeline contains.
            skops_trusted_types=_own_skops_types(model),
        )
        logger.info(
            "[%s] roc_auc=%.4f f1=%.4f profit=%.0f EUR (threshold=%.2f, TP=%d FP=%d)",
            family,
            metrics["roc_auc"],
            metrics["f1"],
            metrics["business_profit_eur"],
            threshold,
            metrics["tp"],
            metrics["fp"],
        )
        return {
            "family": family,
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
            "metrics": metrics,
        }


def get_champion(client: MlflowClient, model_name: str, alias: str):
    try:
        return client.get_model_version_by_alias(model_name, alias)
    except MlflowException:
        return None


def score_champion_on_val(champion_uri: str, val: pd.DataFrame) -> dict | None:
    """Re-score the current champion on today's validation window (apples-to-apples)."""
    try:
        model = mlflow.sklearn.load_model(champion_uri)
        proba = model.predict_proba(val[MODEL_FEATURES])[:, 1]
        threshold = float(getattr(model, "threshold", 0.5))
        return evaluate(val[TARGET_COL], proba, threshold)
    except Exception as exc:  # noqa: BLE001 - fall back to logged metrics
        logger.warning("Could not re-score champion (%s); using its logged metrics", exc)
        return None


def is_better(challenger: dict, champion: dict) -> bool:
    c, k = challenger[PRIMARY_METRIC], champion[PRIMARY_METRIC]
    if not np.isclose(c, k):
        return c > k
    return challenger[TIEBREAK_METRIC] > champion[TIEBREAK_METRIC]


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
    calibration_days: int = 30,
    embargo_days: int = 0,
) -> dict:
    """Train model using Feast historical features and promote @champion in MLflow."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not entity_input.exists():
        raise FileNotFoundError(f"Entity dataset not found: {entity_input}")

    settings = Settings.from_env()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient()

    df = load_training_frame(entity_input, feast_repo)
    split = temporal_split(df, cutoff_date, embargo_days=embargo_days)
    stats = split_summary(split)
    logger.info("Temporal split @ %s: %s", cutoff_date, json.dumps(stats))

    with mlflow.start_run(run_name="train_and_gate") as parent:
        mlflow.set_tag("stage", "training_pipeline")
        mlflow.log_params(
            {
                "cutoff_date": cutoff_date,
                "embargo_days": embargo_days,
                "calibration_days": calibration_days,
                "feature_view": FEATURE_VIEW_NAME,
                "profit_formula": "TP*13000 - FP*2000",
            }
        )
        mlflow.log_metrics(stats)

        results = [train_family(f, split, calibration_days, stats) for f in MODEL_FAMILIES]
        challenger = max(
            results, key=lambda r: (r["metrics"][PRIMARY_METRIC], r["metrics"][TIEBREAK_METRIC])
        )
        mlflow.log_dict({r["family"]: r["metrics"] for r in results}, "candidate_comparison.json")

        current = get_champion(client, model_name, champion_alias)
        champion_metrics = None
        if current is not None:
            champion_metrics = (
                score_champion_on_val(f"models:/{model_name}@{champion_alias}", split.val)
                or client.get_run(current.run_id).data.metrics
            )

        promote = champion_metrics is None or is_better(challenger["metrics"], champion_metrics)
        decision = {
            "challenger_family": challenger["family"],
            "challenger_run_id": challenger["run_id"],
            "challenger_metrics": challenger["metrics"],
            "champion_version": current.version if current else None,
            "champion_metrics_on_val": champion_metrics,
            "promoted": promote,
        }

        if promote:
            mv = mlflow.register_model(challenger["model_uri"], model_name)
            client.set_registered_model_alias(model_name, champion_alias, mv.version)
            for key in (PRIMARY_METRIC, TIEBREAK_METRIC, "f1", "decision_threshold"):
                client.set_model_version_tag(
                    model_name, mv.version, key, str(challenger["metrics"][key])
                )
            client.set_model_version_tag(
                model_name, mv.version, "model_family", challenger["family"]
            )
            decision["new_champion_version"] = mv.version
            logger.info(
                "PROMOTED %s (v%s) to @%s — profit %.0f EUR vs champion %s",
                challenger["family"],
                mv.version,
                champion_alias,
                challenger["metrics"][PRIMARY_METRIC],
                "none" if champion_metrics is None else f"{champion_metrics[PRIMARY_METRIC]:.0f}",
            )
        else:
            logger.info(
                "Champion v%s kept — challenger %s profit %.0f <= champion %.0f EUR",
                current.version,
                challenger["family"],
                challenger["metrics"][PRIMARY_METRIC],
                champion_metrics[PRIMARY_METRIC],
            )

        mlflow.set_tags(
            {
                "champion_gate": "promoted" if promote else "rejected",
                "challenger_family": challenger["family"],
            }
        )
        mlflow.log_dict(decision, "champion_gate_decision.json")
        decision["parent_run_id"] = parent.info.run_id
    return decision


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Train churn model via Feast & register @champion in MLflow."
    )
    parser.add_argument(
        "--entity-input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Path to labeled T0 entity dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=settings.feast_repo_path,
        help="Path to Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--experiment-name",
        default="corptech-employee-churn",
        help="MLflow experiment name (default: corptech-employee-churn).",
    )
    parser.add_argument(
        "--model-name",
        default=settings.mlflow_model_name,
        help=f"MLflow registered model name (default: {settings.mlflow_model_name}).",
    )
    parser.add_argument(
        "--champion-alias",
        default=settings.mlflow_champion_alias,
        help=f"MLflow alias for production model (default: {settings.mlflow_champion_alias}).",
    )
    parser.add_argument(
        "--cutoff-date",
        default="2026-05-15",
        help="Temporal train/validation cutoff date YYYY-MM-DD (default: 2026-05-15).",
    )
    parser.add_argument(
        "--calibration-days",
        type=int,
        default=30,
        help="Days at the end of the training window used to tune the profit threshold.",
    )
    parser.add_argument(
        "--embargo-days",
        type=int,
        default=0,
        help="Optional gap before the cutoff dropped from training (label-horizon purge).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        entity_input=args.entity_input,
        feast_repo=args.feast_repo,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        champion_alias=args.champion_alias,
        cutoff_date=args.cutoff_date,
        calibration_days=args.calibration_days,
        embargo_days=args.embargo_days,
    )
