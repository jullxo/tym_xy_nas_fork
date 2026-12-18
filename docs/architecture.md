# MLOps Architecture Design Document

> Production MLOps stack for the CorpTech **30-day Employee Churn** model: PySpark features →
> Feast (MinIO + Redis) → MLflow tracking & registry (`@champion`) → decoupled batch scoring →
> Evidently drift monitoring → Prometheus Pushgateway / Postgres → Grafana.
>
> All numbers below come from the run on the real 200-day Cloudflare R2 dataset
> (`R2_PREFIX=course-2026/archives`; T0 211,051 rows, 1.55 % positives) on 2026-12-18. Regenerate
> them with `docker compose exec -T spark-jupyter python scripts/summarize_results.py`.

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    Raw["Parquet Splits (T0 / T1 / T2)"] --> Spark["PySpark Feature Engineering"]
    Spark --> MinIO[("MinIO: feast-offline")]
    MinIO --> Feast["Feast Feature Store"]
    Feast --> Redis[("Redis Online Store")]
    Feast --> Train["02_train_model.py (Temporal Split)"]
    Train --> MLflow["MLflow Tracking & Registry (@champion)"]
    MLflow --> MinIOArt[("MinIO: mlflow artifacts")]
    MLflow --> Infer["03_batch_inference.py"]
    Raw --> Infer
    Infer --> Preds["Predictions Parquet (T0 ref / T1 / T2)"]
    Preds --> Monitor["04_drift_monitoring.py (Evidently 0.7)"]
    Monitor --> Pushgw["Prometheus Pushgateway"]
    Pushgw --> Prom["Prometheus"]
    Monitor --> PG[("Postgres: mlops_monitoring.drift_runs")]
    Prom --> Grafana["Grafana Dashboard & Alerts"]
    PG --> Grafana
```

### Code layout

| Module | Role | May import |
| :--- | :--- | :--- |
| `src/common/feature_engineering.py` | Single source of truth for feature definitions (rolling windows, feature lists) | PySpark only |
| `feature_repo/features.py` | Feast `Entity`, `FileSource`, `FeatureView` | Feast |
| `src/01_build_features.py` | Spark → MinIO offline table, `feast apply`, materialize, PIT + online checks | feature_engineering, Feast |
| `src/common/modeling.py`, `src/common/feast_utils.py` | Training helpers (pipelines, profit metric, threshold search, chunked PIT join) — shared by notebook & `02` | sklearn, LightGBM, Feast |
| `src/02_train_model.py` | Feast PIT training frame, temporal split, MLflow logging, champion gate | modeling, Feast, MLflow |
| `src/03_batch_inference.py` | Scores a batch with `models:/corptech_employee_churn@champion` | feature_engineering, MLflow **(no training code)** |
| `src/04_drift_monitoring.py` | Evidently report → Pushgateway + Postgres | Evidently, prometheus_client, psycopg2 |

---

## 2. Feast Point-in-Time Join & Leakage Prevention (Milestone 1)

1. **Rolling windows.** Per employee, ordered by `event_timestamp`:
   `Window.partitionBy("emp_id").orderBy("event_timestamp").rowsBetween(-6, 0)` (7d) and
   `rowsBetween(-29, 0)` (30d). The frame ends at `currentRow`, so a value at day *D* aggregates
   only day *D* and the preceding days — never a later row. The snapshot data is dense (exactly
   one row per employee per calendar day — verified: 0 gaps), so *N rows = N calendar days*; with
   gaps, `rangeBetween` on epoch seconds would be the correct alternative. Day *D*'s own hours are
   known at the end of day *D*, while the label looks at days *D+1 … D+30*, so including the
   current row is not leakage. Unit test `tests/test_pipeline.py::test_rolling_features_are_trailing_only`
   uses a strictly increasing `daily_hours` series, where any look-ahead would change the mean.
2. **Feature definitions** (`feature_repo/features.py`):
   - `Entity(name="emp_id", join_keys=["emp_id"], value_type=STRING)`
   - `FileSource(path="s3://feast-offline/features/employee_churn_features.parquet",
     timestamp_field="event_timestamp", created_timestamp_column="created_timestamp",
     s3_endpoint_override=FEAST_S3_ENDPOINT_URL)`
   - `FeatureView("employee_churn_features", ttl=365d, online=True)` with 21 features
     (5 rolling + 3 categorical + 13 numeric profile/activity/survey).
   - `created_timestamp` (`current_timestamp()` at build time) lets Feast de-duplicate if the
     same `(emp_id, event_timestamp)` is rebuilt.
3. **Point-in-time join.** `get_historical_features(entity_df, …)` returns, for each entity row
   `(emp_id, t)`, the latest feature row with `event_timestamp <= t` (within the TTL). It never
   picks a feature row from after `t`. `01_build_features.py` proves this: for 500 sampled rows at
   day *D* it queries Feast at `D − 1 s` and asserts that every result equals the offline value of
   day *D − 1* (0 mismatches). The training frame preserves the exact entity row count.
   - Feast's `file` offline store implements the join as a per-key merge, which explodes to
     tens of millions of intermediate rows for the full T0 spine and caused an OOM. The join
     therefore runs in batches of 150 employees (`src/common/feast_utils.py`). Keys never cross
     batches, so the result is identical.
4. **Write path.** Spark writes to a local staging directory, then pyarrow/s3fs publishes one
   Parquet object to MinIO. Feast's file store reads a single object most reliably, and the
   script does not depend on Spark↔Arrow JVM flags.
5. **Online store.** `store.materialize(start, end)` loads the latest row per employee into
   Redis; `get_online_features` for `EMP_0001` returns non-null values.

- **Offline Store URI:** `s3://feast-offline/features/employee_churn_features.parquet`
- **Registry:** `s3://feast-offline/registry/registry.db`
- **Online Store:** Redis (`redis:6379`)
- **Rolling Features Implemented:** `avg_daily_hours_7d`, `avg_daily_hours_30d`,
  `overtime_days_7d` (days with `daily_hours > 9.0`), `weekend_work_days_30d`,
  `avg_billable_ratio_30d`, plus `created_timestamp`.

---

## 3. Experiment Comparison & Champion Promotion Policy (Milestone 2)

**Setup (identical for both families, `notebooks/sandbox.ipynb` and `src/02_train_model.py`):**

- Strict chronological split: train `event_timestamp < 2026-05-15`, validation `>= 2026-05-15`
  (expected on real R2 data: 158,434 / 52,617 rows, 1.42 % / 1.93 % positives). No random split:
  daily rows of the same employee are highly autocorrelated, so a random split would leak the
  future into training.
- Preprocessing inside the sklearn `Pipeline`: `SimpleImputer(median)` for numerics (makes the
  model robust to the `T2` eNPS NULL bug), `StandardScaler` (LR only), `OneHotEncoder(handle_unknown="ignore")`
  for `department`, `seniority_level`, `work_mode`.
- Class imbalance (~1.5 % positives): `class_weight="balanced"` (LR), `is_unbalance=True` (LightGBM).
- **Decision threshold for Business Profit** `= TP × 13,000 − FP × 2,000`: chosen on an *inner*
  calibration window (the last 30 days of the training period) with a model fitted on the earlier
  part. The chosen threshold is then fixed. The validation set is used only for the reported
  metrics, so the numbers are not optimistically tuned on validation. The threshold is stored
  *inside* the registered model (`sklearn.model_selection.FixedThresholdClassifier`), so
  inference needs no hyperparameter. Break-even precision is 2,000 / 15,000 = 13.3 %.
- Logged per family (nested MLflow run): hyperparameters, feature list (`features.json` and a
  `features` param), `roc_auc`, `f1`, `precision`, `recall`, `business_profit_eur`, confusion
  counts, split statistics, `feature_importance.png` (+ JSON), and the model with
  `infer_signature(...)` + input example. The parent run `train_and_gate` stores
  `candidate_comparison.json` and `champion_gate_decision.json`.

Split on real data (identical to `SANITY_CHECKS.md`): train 158,434 rows / 2,246 positives
(1.42 %, 84 churned employees); validation 52,617 rows / 1,016 positives (1.93 %, 50 employees).

| Model | Temporal Split Cutoff | Validation ROC-AUC | Validation F1 | Business Profit (EUR) | Threshold | TP / FP | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | **0.8581** | 0.2080 | 238,000 | 0.80 | 424 / 2,637 | No |
| LightGBM (Challenger) | `2026-05-15` | 0.7960 | **0.3853** | **3,311,000** | 0.25 | 277 / 145 | **Yes (v1)** |

**Interpretation.** Logistic Regression ranks employees better overall (higher ROC-AUC), but at
the threshold chosen on the calibration window it flags 3,061 employee-days, of which 2,637 are
false alarms at €2,000 each, so almost all of the €5.5 M saved on its 424 true positives is spent
on interventions. LightGBM is far more precise (precision 66 % vs 14 %, just above the 13.3 %
break-even for LR), so it earns ~14× more. ROC-AUC alone would have picked the wrong model; the
promotion gate therefore uses Business Profit as the primary metric.

- **Promotion Gate Logic:**
  1. Both families are trained. The one with the higher validation `business_profit_eur`
     (ROC-AUC as tie-breaker) becomes the *challenger*.
  2. `MlflowClient().get_model_version_by_alias("corptech_employee_churn", "champion")`. If the
     model or alias does not exist yet (`MlflowException`), there is no champion and the
     challenger is promoted automatically (first deployment).
  3. If a champion exists, it is **re-scored on the current validation window** (its own embedded
     threshold), so both models are compared on the same data. If loading fails, the champion's
     logged metrics are the fallback.
  4. Only if the challenger has strictly higher Business Profit (or equal profit and higher
     ROC-AUC): `mlflow.register_model(...)` → new version →
     `set_registered_model_alias(name, "champion", version)`, plus version tags (profit,
     ROC-AUC, F1, threshold, family). Otherwise nothing is registered and the parent run is tagged
     `champion_gate=rejected`. A second `make train` on unchanged data confirms this: _"Champion
     v1 kept"_.
- Optional `--embargo-days N` drops the last *N* days before the cutoff from training. Their
  30-day labels overlap the validation period, so a stricter evaluation can purge them. Default
  `0` matches the reference split counts.

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

**Batch inference (M3).** `03_batch_inference.py` loads
`models:/corptech_employee_churn@champion` via `mlflow.pyfunc.load_model`. It reads the required
input columns from the registered **signature**, recomputes the same rolling features with the
shared `feature_engineering` module (no import from training code; enforced by a unit test), and
writes `emp_id`, `event_timestamp`, all inputs, `prediction`, `prediction_proba`, `batch_name`,
`model_uri` and the resolved `model_version`. `make infer` also scores `T0` →
`data/predictions_T0_reference.parquet`, the reference distribution for prediction drift.
Limitation: a standalone batch has no history before its first day, so the first 6 / 29 days use
partial windows. T0 had the same warm-up at 2026-01-01.

**Monitoring (M4).** Evidently 0.7 `DataDriftPreset(method="psi")` over 16 raw input columns +
`prediction_proba`, `ValueDrift(prediction_proba, psi)`, `MissingValueCount(enps_score)`. A column
counts as drifted when PSI > 0.1. `mlops_dataset_drift_detected = 1` when **any** of these holds:

| Rule | Threshold | Rationale |
| :--- | :---: | :--- |
| Share of drifted columns | `>= 0.30` | broad dataset shift |
| PSI of `prediction_proba` | `>= 0.20` | model output moved significantly (proxy for performance change while labels are 30 days away) |
| Any single input PSI (excluding calendar features `tenure_years`, `months_since_promotion`) | `>= 1.0` | severe covariate shift on one feature |

`tenure_years` and `months_since_promotion` grow deterministically with the calendar, so they drift
"naturally" between T0 (Jan–Jun) and July/August. They are reported but cannot raise the alarm on
their own. Grafana's provisioned alerts: **Dataset Drift Detected** (`max(mlops_dataset_drift_detected) > 0`)
and **Upstream eNPS Missing Values Spike** (`mlops_missing_value_ratio{feature="enps_score"} > 0.05`).

| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob | `daily_hours` PSI | Max input PSI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | No (**STABLE**) | 0.118 (2/17) | 0.0685 | 0.000 | 5.28 | 0.0076 | 0.0043 | 0.705 (`months_since_promotion`) |
| `T2_drift` | **Yes (DRIFT ALERT)** | 0.235 (4/17) | **0.3225** | **0.150** | **7.40** | 0.0053 | **4.4115** | 4.4115 (`daily_hours`) |

- Drifted columns (PSI > 0.1): T1 = `months_since_promotion` (0.705), `tenure_years` (0.233);
  T2 = the same two + `daily_hours` (4.41) + `prediction_proba` (0.32).
- Drift reasons logged for T2: `prediction PSI 0.322 >= 0.2; daily_hours PSI 4.411 >= 1.0`.
  T1 triggers no rule (the two calendar features are excluded from the severe-shift rule).
- `enps_score` PSI stays ≈ 0.01 in both batches although 15 % of T2 values are NULL.
- Grafana: T1 shows **STABLE** with no firing alert. After T2 both provisioned rules
  (*Dataset Drift Detected*, *Upstream eNPS Missing Values Spike*) are **Firing**.

### Incident diagnosis: `T2_drift`

1. **Covariate shift — `daily_hours` +40 %.** PSI jumps from 0.004 to 4.41 and the batch mean
   from 5.28 to 7.40 h. The rolling features built on it (`avg_daily_hours_7d/30d`,
   `overtime_days_7d`) shift with it. The model's output moves too (prediction PSI 0.32), but
   **downwards**: mean predicted churn probability falls from 0.0076 to 0.0053. In the training
   data, employees who are about to leave log fewer hours (disengagement, leave, notice period),
   so the model reads "more hours" as "less churn risk". A batch where everybody suddenly logs
   +40 % looks healthier than it is, and real churners get pushed below the threshold. This is
   the dangerous direction: a silent rise in false negatives, each a missed €13,000 saving, with
   no error anywhere in the pipeline.
2. **Upstream data-quality bug — 15 % NULL `enps_score`** (3,117 rows on real data, 0 in T0/T1).
   The eNPS *distribution* of the non-null values barely moves (PSI ≈ 0.01), so a pure
   drift check would miss it. Only the missing-value metric catches it, and it fires the separate
   DQ alert.
3. **Why inference does not crash on T2.** The median `SimpleImputer` inside the registered
   pipeline silently fills the NULLs with the training median, and tree/linear models accept any
   numeric range. `03_batch_inference.py` only logs a warning (`enps_score has 15.0% NULLs`). The
   batch "succeeds" but produces systematically shifted scores. This silent
   degradation is why input/prediction monitoring is needed while ground truth arrives only 30 days later.
4. **Natural drift in T1** (`months_since_promotion` PSI 0.71, `tenure_years` 0.23) is expected
   calendar ageing (both grow with the snapshot date between Jan–Jun and July), not an incident.
   It is reported but cannot trigger the alarm on its own.

### Remediation

- **Fix upstream first, do not retrain on broken data.** The eNPS NULL spike points to a broken
  survey-ingestion join (the T2 window is a copy of T1 with corruption injected). Add a DQ gate before
  scoring: block or quarantine a batch when `enps_score` NULL share > 5 % or `daily_hours`
  PSI > 1, and alert the data owner.
- Check the `daily_hours` source (timesheet duplication, unit/aggregation change such as
  counting weekends or double-booking). If the shift is real (e.g. a crunch period), collect labels
  and retrain on recent data. The champion gate then decides whether the new model is promoted.
- Until resolved, do not trust the T2 scores. The model under-flags, so a low churn list is not
  good news. Fall back to the last trusted batch or a manual HR review instead of acting on it.
- Long term: store inference features in Feast (push source) to reuse exact history for the
  rolling windows, and schedule `make infer && make monitor` per batch (e.g. Airflow/cron).

### Grafana Dashboard Screenshots

Workflow (Grafana alerts evaluate `max()` across batches, so take the healthy screenshot
**before** pushing T2): `make reset-monitoring && make monitor-t1` → screenshot →
`make monitor-t2` → wait ~30 s for alert evaluation → screenshot.

- **Healthy Batch (`T1_normal`):** ![T1 stable](images/grafana_T1_normal.png)
- **Drift & DQ Alert (`T2_drift`):** ![T2 drift alert](images/grafana_T2_drift.png)
- **Alert rules firing:** ![Alert list](images/grafana_alerts_firing.png)
