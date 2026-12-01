"""Part 1 Tasks 3 & 3b + Part 2 Calibration & Uncertainty.

Owner: Person 2 — Predictive Modeling
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def run_modeling_and_train(
    pack_dir: str | Path,
    artifacts_dir: str | Path,
) -> dict[str, Any]:
    """Compare models (LogReg, HGB, kNN, MLP) on chronological split, calibrate, and save artifacts/.

    Returns a dictionary matching results.json keys:
        {
            "self_reported_holdout_recall": float,
            "validation": {
                "logistic": {"auc": float, "recall_at_15": float, "brier": float, "cost": float},
                "hgb": {"auc": float, "recall_at_15": float, "brier": float, "cost": float},
                "knn_fixed": {"k": int, "auc": float, "recall_at_15": float, "brier": float, "cost": float},
                "nn": {"auc": float, "recall_at_15": float, "hidden_layers": list[int], "early_stopping": bool},
            },
            "knn_scaling": "scaled" | "unscaled",
            "nn_scaling": {"auc_scaled": float, "auc_unscaled": float},
            "nn_decision": "deploy" | "do_not_deploy",
            "decision": {
                "calibration": {
                    "method": str,
                    "split": str,
                    "brier_before": float,
                    "brier_after": float,
                },
                "uncertainty": {
                    "metric": str,
                    "point": float,
                    "ci_low": float,
                    "ci_high": float,
                    "method": "bootstrap",
                    "n_resamples": int,
                },
            },
        }
    """
    raise NotImplementedError("Person 2 TODO: implement Task 3, Task 3b & Part 2 calibration/uncertainty.")
