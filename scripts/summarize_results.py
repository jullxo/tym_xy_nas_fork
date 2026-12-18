"""Print the Markdown result tables for `docs/architecture.md` (sections 3 and 4).

Reads the latest `train_and_gate` run from MLflow (candidate metrics + gate decision) and the
drift summaries written next to the Evidently HTML reports (`reports/drift_*.json`).

    docker compose exec -T spark-jupyter python scripts/summarize_results.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.common.config import Settings  # noqa: E402

LABELS = {"logreg": "Logistic Regression (Baseline)", "lightgbm": "LightGBM (Challenger)"}


def model_table(experiment: str = "corptech-employee-churn") -> str:
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(Settings.from_env().mlflow_tracking_uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        return "_No MLflow experiment found — run `make train` first._"
    runs = client.search_runs(
        [exp.experiment_id],
        filter_string="tags.stage = 'training_pipeline'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        return "_No train_and_gate run found._"
    run = runs[0]
    local = Path(client.download_artifacts(run.info.run_id, "candidate_comparison.json"))
    candidates = json.loads(local.read_text("utf-8"))
    decision = json.loads(
        Path(client.download_artifacts(run.info.run_id, "champion_gate_decision.json")).read_text(
            "utf-8"
        )
    )
    cutoff = run.data.params.get("cutoff_date", "?")
    lines = [
        "| Model | Temporal Split Cutoff | Validation ROC-AUC | Validation F1 | "
        "Business Profit (EUR) | Threshold | Promoted to `@champion`? |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for family, m in candidates.items():
        promoted = decision["promoted"] and decision["challenger_family"] == family
        lines.append(
            f"| {LABELS.get(family, family)} | `{cutoff}` | {m['roc_auc']:.4f} | {m['f1']:.4f} | "
            f"{m['business_profit_eur']:,.0f} | {m['decision_threshold']:.2f} | "
            f"{'**Yes**' if promoted else 'No'} |"
        )
    stats = {
        k: int(v) if k.endswith(("rows", "positives", "employees")) else round(v, 4)
        for k, v in run.data.metrics.items()
        if k.startswith(("train_", "val_"))
    }
    lines.append("")
    lines.append(f"Split statistics: `{json.dumps(stats)}`")
    return "\n".join(lines)


def drift_table() -> str:
    lines = [
        "| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | "
        "`enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob | "
        "`daily_hours` PSI |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for batch in ("T1_normal", "T2_drift"):
        path = ROOT / "reports" / f"drift_{batch}.json"
        if not path.exists():
            lines.append(f"| `{batch}` | _run `make monitor`_ | | | | | | |")
            continue
        s = json.loads(path.read_text("utf-8"))
        lines.append(
            f"| `{batch}` | {'**Yes**' if s['dataset_drift_detected'] else 'No'} | "
            f"{s['drifted_features_share']:.3f} ({s['drifted_features_count']} cols) | "
            f"{s['prediction_drift_score']:.4f} | {s['enps_missing_ratio']:.3f} | "
            f"{s['daily_hours_mean']:.2f} | {s['mean_predicted_prob']:.4f} | "
            f"{s['feature_psi'].get('daily_hours', 0.0):.4f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print("## Section 3 — model comparison\n")
    print(model_table())
    print("\n## Section 4 — drift monitoring\n")
    print(drift_table())
