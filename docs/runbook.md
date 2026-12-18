# Operations Runbook

> **Instructions:** Keep this runbook updated with verified commands, troubleshooting notes, and port/credential references for operating the local MLOps stack.

---

## 1. Prerequisites & First Boot

- **Required:** Docker Desktop (with Docker Compose v2)
- **Optional (local linting / tests without Docker):** [`uv`](https://docs.astral.sh/uv/)

1. Create `.env` from the example template:
   ```bash
   cp .env.example .env
   ```
2. Build and start all services:
   ```bash
   make up
   # Windows PowerShell:
   .\scripts\run.ps1 -Task up
   ```
3. Verify all containers are running / healthy (`minio-init` should exit `0`):
   ```bash
   docker compose ps
   ```

---

## 2. Downloading & Seeding Datasets (`T0`, `T1`, `T2`)

### Primary: Cloudflare R2 Landing Dataset (same bucket as `spark-lakehouse-starter`)
1. Populate `R2_ACCOUNT_ID`, `R2_BUCKET_NAME`, `R2_PREFIX=course-2026`, `R2_STUDENT_ACCESS_KEY_ID`, and `R2_STUDENT_SECRET_ACCESS_KEY` in `.env` (or pass `--url` / set `DATASET_DOWNLOAD_URL`).
2. Download & verify checksums into `./data/landing`:
   ```bash
   ./scripts/download_data.sh
   # Windows PowerShell: .\scripts\download_data.ps1
   # Verify existing files only: ./scripts/download_data.sh --verify-only
   ```
3. Build `data/raw_T0_train.parquet`, `data/raw_T1_prod_normal.parquet`, and `data/raw_T2_prod_drift.parquet` (auto-downloads from R2 if `./data/landing` is empty and `.env` is configured):
   ```bash
   make seed-data
   # PowerShell: .\scripts\run.ps1 -Task seed-data
   ```

### Optional Fallbacks: Custom Landing Path or Offline Synthetic Demo
```bash
# Convert an already-downloaded landing directory from another path:
uv run python scripts/seed_data.py --from-landing ../spark-lakehouse-starter/data/landing

# Offline synthetic dataset when Cloudflare R2 credentials are not set:
make seed-data-synthetic
# PowerShell: .\scripts\run.ps1 -Task seed-data-synthetic
```

---

## 3. Running Milestones 1–4

```bash
# Milestone 1: PySpark rolling features -> MinIO, feast apply, materialize Redis, PIT + online checks
make build-features            # log ends with "PIT check OK" and "Online features for EMP_0001"

# Milestone 2: Feast PIT training frame, LR vs LightGBM, MLflow logging, @champion gate
make train                     # "PROMOTED lightgbm (v1) to @champion" or "Champion vN kept"

# Milestone 3: score T0 (drift reference), T1_normal and T2_drift via models:/...@champion
make infer

# Milestone 4: Evidently -> Pushgateway + Postgres (screenshot workflow below)
make reset-monitoring
make monitor-t1                # -> Grafana shows STABLE, no alert firing  (screenshot 1)
make monitor-t2                # -> DRIFT ALERT + eNPS missing spike firing (screenshot 2)

# Result tables for docs/architecture.md
docker compose exec -T spark-jupyter python scripts/summarize_results.py
```

*(On Windows without GNU `make`, substitute `.\scripts\run.ps1 -Task <task>`, e.g.
`-Task monitor-t1`.)*

The experiment notebook `notebooks/sandbox.ipynb` (JupyterLab `http://localhost:8888`) runs
after `make build-features`; it logs to the separate MLflow experiment
`corptech-employee-churn-sandbox`.

### Grafana screenshots (Milestone 4 deliverable)

1. Open `http://localhost:3000` (`admin`/`admin`) → Dashboards → *MLOps Monitoring* →
   **CorpTech Churn MLOps — Drift & Data Quality Monitor**.
2. After `make reset-monitoring && make monitor-t1`: status stat = **STABLE**, low PSI,
   Alerting → Alert rules shows both rules *Normal*. Save as `docs/images/grafana_T1_normal.png`.
3. After `make monitor-t2`, wait ~30 s (rule interval 10 s + Prometheus scrape): **DRIFT ALERT**,
   `enps_score` missing gauge 0.15, both rules *Firing*. Save `docs/images/grafana_T2_drift.png`
   and `docs/images/grafana_alerts_firing.png`.

The alert rules use `max(...)` over all pushed batches, so once T2 is in Pushgateway the alerts
fire regardless of T1. Use `make reset-monitoring` to start clean.

## 4. Service Endpoints & Default Credentials

| Service | URL | Default Credentials |
| :--- | :--- | :--- |
| JupyterLab | `http://localhost:8888` | Token disabled (local dev) |
| Spark UI *(active job)* | `http://localhost:4040` | — |
| MLflow UI | `http://localhost:5000` | — |
| MinIO Console | `http://localhost:9001` | `minioadmin` / `minioadmin` |
| Prometheus | `http://localhost:9090` | — |
| Pushgateway | `http://localhost:9091` | — |
| Grafana | `http://localhost:3000` | `admin` / `admin` |

---

## 5. Verification & Troubleshooting

See [**`docs/SANITY_CHECKS.md`**](./SANITY_CHECKS.md) for expected row counts, class balance numbers, Feast/MLflow verification steps, and Grafana drift benchmarks across `T0`, `T1`, and `T2`.

```bash
# Run unit tests
make test

# Run Ruff lint & format checks
make lint

# Inspect Grafana or MLflow logs
docker compose logs -f grafana mlflow
```

### Verification queries

```bash
curl -fsS http://localhost:9091/metrics | grep mlops_          # Pushgateway gauges per batch
docker compose exec -T postgres psql -U mlops -d mlops_monitoring -c \
  "SELECT batch_name, model_version, dataset_drift_detected, round(max_feature_psi::numeric,3) AS max_psi, round(enps_missing_ratio::numeric,3) AS enps_null, evaluated_at FROM drift_runs ORDER BY id;"
docker compose exec -T spark-jupyter feast -c feature_repo feature-views list
```

### Troubleshooting notes

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `make train` killed / container OOM during `get_historical_features` | Feast `file` offline store does the PIT join as a per-key merge (≈ employees × days² rows) | Already handled: `src/common/feast_utils.py` joins in batches of 150 employees. Lower `employees_per_chunk` if Docker Desktop has < 6 GB RAM. |
| `MlflowException: ... untrusted types ... numpy.dtype` when logging the model | MLflow 3 saves sklearn models with secure `skops` | `02_train_model.py` passes `skops_trusted_types` computed from our own trained pipeline. |
| `models:/corptech_employee_churn@champion` not found in `make infer` | `make train` has not promoted a model yet | Run `make train`; check MLflow UI → Models → alias `champion`. |
| `Registry file not found` / Feast cannot reach S3 | MinIO not up or `FEAST_S3_ENDPOINT_URL` missing | `docker compose ps` (`minio-init` must exit 0); the endpoint is set in `docker-compose.yml`. |
| Grafana T1 screenshot already shows **DRIFT** | T2 metrics still in Pushgateway (alerts use `max()` across batches) | `make reset-monitoring && make monitor-t1`, wait ~30 s. |
| Grafana alert does not fire after `monitor-t2` | Rule interval 10 s + scrape interval | Wait 30–60 s, refresh *Alerting → Alert rules*; check `http://localhost:9090` for `mlops_dataset_drift_detected`. |
| Prediction drift PSI = 0 | `data/predictions_T0_reference.parquet` missing | Run the full `make infer` (it scores T0 first). |
| `ModuleNotFoundError: distutils` when running PySpark locally | PySpark 3.5 + Python 3.12 | Use Python 3.11 (the Docker image) or the container. |
| Spark `toPandas()` Arrow errors on Java 21 | Arrow needs extra JVM flags on newer JDKs | Scripts avoid `toPandas()` (Spark writes Parquet, pandas reads it). Docker uses Java 17. |
| Port already in use (5432, 5000, 3000 …) | Local services | Change the `*_PORT` values in `.env` (only host ports change). |
