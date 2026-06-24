"""Thin, optional MLflow wrapper for DagsHub-hosted tracking.

Tracking is *opt-in via environment variables* so local/CI runs work with zero config
and zero network. Set these (e.g. in Colab) to log to DagsHub:

    MLFLOW_TRACKING_URI       = https://dagshub.com/<user>/<repo>.mlflow
    MLFLOW_TRACKING_USERNAME  = <dagshub user>
    MLFLOW_TRACKING_PASSWORD  = <dagshub token>
    UPLIFT_EXPERIMENT         = uplift-hillstrom   (optional)

If MLFLOW_TRACKING_URI is unset, every call here is a no-op.
"""
from __future__ import annotations

import os
from contextlib import contextmanager


def _enabled() -> bool:
    return bool(os.environ.get("MLFLOW_TRACKING_URI"))


@contextmanager
def run(run_name: str, cfg: dict):
    """Context manager that opens an MLflow run when configured, else does nothing."""
    if not _enabled():
        yield _NullRun()
        return

    import mlflow
    mlflow.set_experiment(os.environ.get("UPLIFT_EXPERIMENT", "uplift-hillstrom"))
    with mlflow.start_run(run_name=run_name):
        # Log the flattened config so every run is fully reproducible from the UI.
        mlflow.log_params(_flatten(cfg))
        yield _MlflowRun(mlflow)


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


class _NullRun:
    def log_metrics(self, *_a, **_k): pass
    def log_artifact(self, *_a, **_k): pass


class _MlflowRun:
    def __init__(self, mlflow): self._mlflow = mlflow
    def log_metrics(self, metrics: dict):
        # Flatten nested metric dicts (e.g. uplift_at_k) to scalar keys MLflow accepts.
        flat = {k: v for k, v in _flatten(metrics).items() if isinstance(v, (int, float))}
        self._mlflow.log_metrics(flat)
    def log_artifact(self, path: str):
        if os.path.exists(path):
            self._mlflow.log_artifact(path)
