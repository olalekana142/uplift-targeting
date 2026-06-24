"""Training entrypoint: data -> fit learner -> evaluate vs baselines -> persist artifact.

Run:  python -m src.train  [path/to/config.yaml]
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import joblib
import numpy as np
import yaml

# Meta-learners pass numpy arrays to estimators fitted on named frames; the resulting
# sklearn UserWarning is cosmetic and expected by design.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

from src.data import build_dataset
from src.evaluate import evaluate_all, save_qini_plot
from src import tracking
from src.uplift import build_learner


def load_config(path: str = "conf/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _baseline_naive_conversion(data, cfg) -> np.ndarray:
    """Naive baseline: rank by predicted *conversion probability* (the common mistake),
    not uplift. We score it on the same Qini machinery to prove uplift beats it."""
    from src.uplift import make_base_estimator
    from sklearn.base import clone
    m = clone(make_base_estimator(cfg)).fit(data.X_train, data.y_train)
    classes = list(m.classes_)
    return m.predict_proba(data.X_test)[:, classes.index(1)]


def main(config_path: str = "conf/config.yaml") -> dict:
    cfg = load_config(config_path)
    np.random.seed(cfg["seed"])

    print(f"[train] building dataset '{cfg['dataset']['name']}' ...")
    data = build_dataset(cfg)
    print(f"[train] train={len(data.X_train):,}  test={len(data.X_test):,}  "
          f"features={len(data.feature_names)}  "
          f"treat_rate={data.t_train.mean():.2f}  base_outcome={data.y_train.mean():.3f}")

    run_name = f"{cfg['model']['learner']}-{cfg['model']['base_estimator']}"
    with tracking.run(run_name, cfg) as tracker:
        print(f"[train] fitting {cfg['model']['learner']} ({cfg['model']['base_estimator']}) ...")
        learner = build_learner(cfg).fit(data.X_train, data.t_train, data.y_train)
        uplift_test = learner.predict_uplift(data.X_test)

        # --- metrics: model + baselines on identical test set ---
        metrics = {"model": evaluate_all(uplift_test, data.t_test, data.y_test, cfg)}

        rng = np.random.default_rng(cfg["seed"])
        metrics["baseline_random"] = evaluate_all(
            rng.normal(size=len(uplift_test)), data.t_test, data.y_test, cfg)
        metrics["baseline_naive_conversion"] = evaluate_all(
            _baseline_naive_conversion(data, cfg), data.t_test, data.y_test, cfg)

        # --- persist ---
        os.makedirs(os.path.dirname(cfg["paths"]["model_out"]), exist_ok=True)
        os.makedirs(cfg["paths"]["reports_dir"], exist_ok=True)
        joblib.dump(
            {"learner": learner, "feature_names": data.feature_names, "config": cfg},
            cfg["paths"]["model_out"],
        )
        with open(cfg["paths"]["metrics_out"], "w") as f:
            json.dump(metrics, f, indent=2)
        qini_path = os.path.join(cfg["paths"]["reports_dir"], "qini.png")
        save_qini_plot(uplift_test, data.t_test, data.y_test,
                       qini_path, cfg["evaluation"]["n_qini_bins"])

        # --- log to DagsHub MLflow (no-op if not configured) ---
        tracker.log_metrics({
            "model": metrics["model"],
            "baseline_naive_conversion": metrics["baseline_naive_conversion"],
            "baseline_random": metrics["baseline_random"],
        })
        tracker.log_artifact(cfg["paths"]["model_out"])
        tracker.log_artifact(cfg["paths"]["metrics_out"])
        tracker.log_artifact(qini_path)

    print("[train] done.")
    print(f"  model AUUC            : {metrics['model']['auuc']:.4f}")
    print(f"  naive-conversion AUUC : {metrics['baseline_naive_conversion']['auuc']:.4f}")
    print(f"  random AUUC           : {metrics['baseline_random']['auuc']:.4f}")
    print(f"  artifact -> {cfg['paths']['model_out']}")
    return metrics


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "conf/config.yaml")
