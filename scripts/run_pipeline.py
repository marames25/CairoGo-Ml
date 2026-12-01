"""Orchestrate modular src/ tasks and deep-merge outputs cleanly into team_submission/results.json.

Usage:
    python scripts/run_pipeline.py --pack data/CairoGo_pack_v06 --reviews data/reviews --only audit
    python scripts/run_pipeline.py --pack ../CairoGo_pack_v06 --reviews ../CairoGo_common/reviews --only all
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_DIR = ROOT / "team_submission"
sys.path.insert(0, str(SUBMISSION_DIR))


def deep_merge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge src dict into dst dict without clobbering sibling keys."""
    for key, val in src.items():
        if isinstance(val, dict) and isinstance(dst.get(key), dict):
            deep_merge(dst[key], val)
        else:
            dst[key] = val
    return dst


def load_team_meta() -> tuple[str, int]:
    """Read leader ID from team_submission/team.csv and derive pack version."""
    team_csv = SUBMISSION_DIR / "team.csv"
    with open(team_csv, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("team.csv has no rows")
    leader_id = str(rows[0]["student_id"]).strip()
    version = int(leader_id[-4:]) % 25
    return leader_id, version


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CairoGo team modules and populate results.json.")
    parser.add_argument("--pack", default=str(ROOT / "data" / "CairoGo_pack_v06"), help="Path to CairoGo_pack_vXX")
    parser.add_argument("--reviews", default=str(ROOT / "data" / "reviews"), help="Path to reviews folder")
    parser.add_argument(
        "--only",
        choices=["all", "audit", "modeling", "recent", "segmentation", "reviews", "local_k", "policy"],
        default="all",
        help="Run a single member's task group or the full pipeline.",
    )
    args = parser.parse_args()

    pack_dir = Path(args.pack).resolve()
    reviews_dir = Path(args.reviews).resolve()
    results_path = SUBMISSION_DIR / "results.json"
    res = json.loads(results_path.read_text(encoding="utf-8-sig"))

    leader_id, version = load_team_meta()
    res["team_id"] = leader_id
    res["version"] = version

    if args.only in ("all", "audit"):
        from src.audit import run_audit_and_mnar
        deep_merge(res, run_audit_and_mnar(pack_dir))

    if args.only in ("all", "modeling"):
        from src.modeling import run_modeling_and_train
        deep_merge(res, run_modeling_and_train(pack_dir, SUBMISSION_DIR / "artifacts"))

        subprocess.run(
            [
                sys.executable,
                str(SUBMISSION_DIR / "predict.py"),
                "--input",
                str(pack_dir / "holdout_inputs.csv"),
                "--output",
                str(SUBMISSION_DIR / "holdout_predictions.csv"),
            ],
            check=True,
        )

    if args.only in ("all", "recent"):
        from src.features import evaluate_recent_repair
        deep_merge(res, evaluate_recent_repair(pack_dir, SUBMISSION_DIR / "artifacts"))

    if args.only in ("all", "segmentation"):
        from src.segmentation import run_segmentation_and_eval
        deep_merge(res, run_segmentation_and_eval(pack_dir, SUBMISSION_DIR))

    if args.only in ("all", "reviews"):
        from src.reviews_nlp import run_reviews_nlp
        deep_merge(res, run_reviews_nlp(reviews_dir))

    if args.only in ("all", "local_k"):
        from src.local_k import run_local_k
        lk_out = run_local_k(pack_dir)
        if "validation_local_k" in lk_out:
            res["validation"]["local_k"] = lk_out["validation_local_k"]
        if "local_k" in lk_out:
            res["local_k"] = lk_out["local_k"]

    if args.only in ("all", "policy"):
        subprocess.run(
            [sys.executable, str(SUBMISSION_DIR / "build_history.py"), str(pack_dir)],
            cwd=str(SUBMISSION_DIR),
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(SUBMISSION_DIR / "policy.py"),
                "--input",
                str(pack_dir / "holdout_inputs.csv"),
                "--predictions",
                str(SUBMISSION_DIR / "holdout_predictions.csv"),
                "--output",
                str(SUBMISSION_DIR / "decisions.csv"),
                "--policy",
                "proposed",
                "--summary",
                str(SUBMISSION_DIR / "dashboard" / "summary.json"),
            ],
            cwd=str(SUBMISSION_DIR),
            check=True,
        )
        from src.decision_baselines import compute_public_holdout_baselines
        deep_merge(res, compute_public_holdout_baselines(pack_dir, SUBMISSION_DIR))

    results_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {results_path}")


if __name__ == "__main__":
    main()
