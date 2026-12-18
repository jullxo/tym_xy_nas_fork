"""Milestone 3: Decoupled batch inference using MLflow Registry (@champion).

This script knows nothing about training: it imports nothing from `02_train_model.py` or the
training helpers, has no hyperparameters or artifact paths, and resolves the model purely by
Registry URI (`models:/corptech_employee_churn@champion`). The required input columns are read
from the registered model *signature*, and the decision threshold travels inside the model
(sklearn `FixedThresholdClassifier`), so `predict()` already returns the business decision.

The only shared code is `src/common/feature_engineering.py`, i.e. the same feature definitions
that built the Feast offline table — guaranteeing train/serve feature parity.
"""

from __future__ import annotations

import argparse
import logging
import re
import tempfile
from pathlib import Path

import mlflow
import pandas as pd

from src.common.config import Settings
from src.common.feature_engineering import (
    CREATED_TIMESTAMP_COL,
    ENTITY_KEY,
    TARGET_COL,
    TIMESTAMP_COL,
    add_rolling_features,
)

logger = logging.getLogger("batch_inference")

ALIAS_URI = re.compile(r"^models:/(?P<name>[^@/]+)@(?P<alias>[^/]+)$")
VERSION_URI = re.compile(r"^models:/(?P<name>[^@/]+)/(?P<version>\d+)$")


def build_batch_features(input_path: Path) -> pd.DataFrame:
    """Compute the same leak-free rolling features used offline on the incoming batch."""
    from src.common.spark_session import get_spark_session

    spark = get_spark_session("corptech-churn-batch-inference")
    try:
        raw = spark.read.parquet(str(input_path))
        if TARGET_COL in raw.columns:  # never let a label leak into scoring
            raw = raw.drop(TARGET_COL)
        features = add_rolling_features(raw).drop(CREATED_TIMESTAMP_COL)
        with tempfile.TemporaryDirectory(prefix="churn_batch_") as tmp:
            staging = str(Path(tmp) / "batch.parquet")
            features.write.mode("overwrite").parquet(staging)
            pdf = pd.read_parquet(staging)
    finally:
        spark.stop()
    pdf[TIMESTAMP_COL] = pd.to_datetime(pdf[TIMESTAMP_COL], utc=True)
    return pdf.sort_values([ENTITY_KEY, TIMESTAMP_COL]).reset_index(drop=True)


def resolve_model_version(model_uri: str) -> str | None:
    """Return the concrete registry version behind an alias/version URI (for lineage)."""
    client = mlflow.tracking.MlflowClient()
    if m := ALIAS_URI.match(model_uri):
        return str(client.get_model_version_by_alias(m["name"], m["alias"]).version)
    if m := VERSION_URI.match(model_uri):
        return m["version"]
    return None


def align_to_signature(pdf: pd.DataFrame, model) -> pd.DataFrame:
    """Select & cast the columns declared in the registered model's input signature."""
    schema = model.metadata.get_input_schema()
    if schema is None:
        raise ValueError("Registered model has no input signature; refusing to guess features")
    cols = schema.input_names()
    missing = [c for c in cols if c not in pdf.columns]
    if missing:
        raise KeyError(f"Batch is missing model input columns: {missing}")
    X = pdf[cols].copy()
    for spec in schema.inputs:
        dtype = str(spec.type)
        if "integer" in dtype and X[spec.name].notna().all():
            X[spec.name] = X[spec.name].astype("int32")
        elif "long" in dtype and X[spec.name].notna().all():
            X[spec.name] = X[spec.name].astype("int64")
        elif "double" in dtype or "float" in dtype:
            X[spec.name] = X[spec.name].astype("float64")
    return X


def run(
    input_path: Path,
    output_path: Path,
    batch_name: str,
    model_uri: str,
) -> pd.DataFrame:
    """Score a production batch using the @champion model from MLflow Registry."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not input_path.exists():
        raise FileNotFoundError(f"Batch not found: {input_path}")

    settings = Settings.from_env()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    pyfunc_model = mlflow.pyfunc.load_model(model_uri)
    estimator = pyfunc_model.get_raw_model()
    model_version = resolve_model_version(model_uri)
    logger.info("Loaded %s (version %s)", model_uri, model_version)

    batch = build_batch_features(input_path)
    X = align_to_signature(batch, pyfunc_model)
    null_share = X.isna().mean()
    for col, share in null_share[null_share > 0].items():
        logger.warning("Input column %s has %.1f%% NULLs (imputed by model)", col, 100 * share)

    proba = estimator.predict_proba(X)[:, 1]
    prediction = estimator.predict(X).astype("int32")

    scored = batch.copy()
    scored["prediction"] = prediction
    scored["prediction_proba"] = proba.astype("float64")
    scored["batch_name"] = batch_name
    scored["model_uri"] = model_uri
    scored["model_version"] = model_version

    if scored["prediction_proba"].isna().any():
        raise AssertionError("NaN probabilities produced")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(output_path, index=False)
    logger.info(
        "Scored %s rows (%s employees) -> %s | flagged=%.2f%% | mean proba=%.4f",
        f"{len(scored):,}",
        f"{scored[ENTITY_KEY].nunique():,}",
        output_path,
        100 * scored["prediction"].mean(),
        scored["prediction_proba"].mean(),
    )
    return scored


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    default_uri = f"models:/{settings.mlflow_model_name}@{settings.mlflow_champion_alias}"
    parser = argparse.ArgumentParser(description="Run batch inference via MLflow @champion.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input production batch Parquet (e.g. data/raw_T1_prod_normal.parquet).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output predictions Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Logical batch identifier (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--model-uri",
        default=default_uri,
        help=f"MLflow Model Registry URI (default: {default_uri}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_path=args.output,
        batch_name=args.batch_name,
        model_uri=args.model_uri,
    )
