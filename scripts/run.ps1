param(
    [ValidateSet(
        "help",
        "up",
        "down",
        "ps",
        "download-data",
        "seed-data",
        "seed-data-synthetic",
        "feast-apply",
        "build-features",
        "train",
        "infer",
        "monitor",
        "monitor-t1",
        "monitor-t2",
        "reset-monitoring",
        "test",
        "lint",
        "clean"
    )]
    [string]$Task = "help",
    [string]$FromLanding = ""
)

$ErrorActionPreference = "Stop"

switch ($Task) {
    "help" {
        Write-Host "CorpTech Employee Churn MLOps Stack (PowerShell Runner)"
        Write-Host "Usage: .\scripts\run.ps1 -Task <up|down|ps|download-data|seed-data|seed-data-synthetic|feast-apply|build-features|train|infer|monitor|monitor-t1|monitor-t2|reset-monitoring|test|lint|clean>"
        Write-Host "Optional: .\scripts\run.ps1 -Task seed-data -FromLanding ..\spark-lakehouse-starter\data\landing"
    }
    "up" { docker compose up -d --build }
    "down" { docker compose down }
    "ps" { docker compose ps }
    "download-data" { docker compose exec -T spark-jupyter python scripts/download_data.py }
    "seed-data" {
        if ($FromLanding) {
            docker compose exec -T spark-jupyter python scripts/seed_data.py --from-landing $FromLanding
        } else {
            docker compose exec -T spark-jupyter python scripts/seed_data.py
        }
    }
    "seed-data-synthetic" { docker compose exec -T spark-jupyter python scripts/seed_data.py --synthetic }
    "feast-apply" { docker compose exec -T spark-jupyter feast -c feature_repo apply }
    "build-features" { docker compose exec -T spark-jupyter python src/01_build_features.py }
    "train" { docker compose exec -T spark-jupyter python src/02_train_model.py }
    "infer" {
        docker compose exec -T spark-jupyter python src/03_batch_inference.py `
            --input data/raw_T0_train.parquet `
            --output data/predictions_T0_reference.parquet `
            --batch-name T0_reference
        docker compose exec -T spark-jupyter python src/03_batch_inference.py `
            --input data/raw_T1_prod_normal.parquet `
            --output data/predictions_T1_normal.parquet `
            --batch-name T1_normal
        docker compose exec -T spark-jupyter python src/03_batch_inference.py `
            --input data/raw_T2_prod_drift.parquet `
            --output data/predictions_T2_drift.parquet `
            --batch-name T2_drift
    }
    "monitor" {
        docker compose exec -T spark-jupyter python src/04_drift_monitoring.py `
            --reference data/raw_T0_train.parquet `
            --current data/predictions_T1_normal.parquet `
            --batch-name T1_normal `
            --html-report reports/drift_T1_normal.html
        docker compose exec -T spark-jupyter python src/04_drift_monitoring.py `
            --reference data/raw_T0_train.parquet `
            --current data/predictions_T2_drift.parquet `
            --batch-name T2_drift `
            --html-report reports/drift_T2_drift.html
    }
    "monitor-t1" {
        docker compose exec -T spark-jupyter python src/04_drift_monitoring.py `
            --reference data/raw_T0_train.parquet `
            --current data/predictions_T1_normal.parquet `
            --batch-name T1_normal `
            --html-report reports/drift_T1_normal.html
    }
    "monitor-t2" {
        docker compose exec -T spark-jupyter python src/04_drift_monitoring.py `
            --reference data/raw_T0_train.parquet `
            --current data/predictions_T2_drift.parquet `
            --batch-name T2_drift `
            --html-report reports/drift_T2_drift.html
    }
    "reset-monitoring" {
        foreach ($batch in @("T1_normal", "T2_drift")) {
            try { Invoke-RestMethod -Method Delete -Uri "http://localhost:9091/metrics/job/corptech_churn_drift/batch/$batch" | Out-Null } catch { }
        }
    }
    "test" { docker compose exec -T spark-jupyter pytest -v }
    "lint" {
        docker compose exec -T spark-jupyter ruff check .
        docker compose exec -T spark-jupyter ruff format --check .
    }
    "clean" {
        Remove-Item -Force -ErrorAction SilentlyContinue data\*.parquet, data\seed_manifest.json, reports\*.html
    }
}
