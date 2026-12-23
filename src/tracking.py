"""Local MLflow tracking: every model run from the scorecard on is logged here.

Why: results must be reproducible and comparable. Runs are stored in mlflow.db
(SQLite) with files under mlruns/, both git-ignored; browse them with
`mlflow ui --backend-store-uri sqlite:///mlflow.db`.
"""
import os
from pathlib import Path

# Keep everything local: no usage telemetry, no console hints.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402  (after the settings above)

ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIMENT = "credit-risk-pd"


def start_experiment() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)


def log_cv_run(run_name: str, params: dict, cv: "pd.DataFrame", artifacts: list = ()) -> str:
    """One run per model: parameters, mean and spread of each fold metric, and output files."""
    metrics = [c for c in ["roc_auc", "gini", "pr_auc", "ks", "brier"] if c in cv]
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics({f"cv_{m}_mean": float(cv[m].mean()) for m in metrics})
        mlflow.log_metrics({f"cv_{m}_std": float(cv[m].std()) for m in metrics})
        for path in artifacts:
            mlflow.log_artifact(str(path))
        return run.info.run_id
