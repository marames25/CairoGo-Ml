"""Lightweight stdlib contract & isolation checks (no pytest dependency).

Usage:
    python scripts/verify_contracts.py --pack data/CairoGo_pack_v06
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_DIR = ROOT / "team_submission"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify predict.py and policy.py contracts.")
    parser.add_argument("--pack", default=str(ROOT / "data" / "CairoGo_pack_v06"), help="Path to CairoGo_pack_vXX")
    args = parser.parse_args()
    pack_dir = Path(args.pack).resolve()

    holdout_path = pack_dir / "holdout_inputs.csv"
    if not holdout_path.exists():
        raise SystemExit(f"Holdout file not found: {holdout_path}")

    df = pd.read_csv(holdout_path).head(25).copy()
    # Inject synthetic unseen customer/driver/category and missing values for robustness check.
    df.loc[df.index[0], "customer_id"] = 999999
    df.loc[df.index[0], "driver_id"] = 999999
    df.loc[df.index[0], "payment_method"] = "instapay_new"
    df.loc[df.index[0], "weather"] = None
    df.loc[df.index[1], "eta_estimate_min"] = None

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        isolated_sub = tmp / "submission"
        shutil.copytree(
            SUBMISSION_DIR,
            isolated_sub,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints"),
        )
        in_csv = tmp / "synthetic_in.csv"
        pred_csv = tmp / "pred.csv"
        dec_1 = tmp / "dec1.csv"
        dec_2 = tmp / "dec2.csv"
        df.to_csv(in_csv, index=False)

        subprocess.run(
            [sys.executable, str(isolated_sub / "predict.py"), "--input", str(in_csv), "--output", str(pred_csv)],
            cwd=str(isolated_sub),
            check=True,
        )
        preds = pd.read_csv(pred_csv)
        assert list(preds.columns) == ["trip_id", "p_fail"], f"Bad predict columns: {list(preds.columns)}"
        assert len(preds) == len(df), "Row count mismatch in predict.py output"
        assert preds["p_fail"].notna().all() and ((preds["p_fail"] >= 0) & (preds["p_fail"] <= 1)).all()

        for dec_out in (dec_1, dec_2):
            subprocess.run(
                [
                    sys.executable,
                    str(isolated_sub / "policy.py"),
                    "--input",
                    str(in_csv),
                    "--predictions",
                    str(pred_csv),
                    "--output",
                    str(dec_out),
                ],
                cwd=str(isolated_sub),
                check=True,
            )
        assert dec_1.read_text(encoding="utf-8") == dec_2.read_text(encoding="utf-8"), "policy.py is not deterministic!"

    print("OK - isolated predict.py and deterministic policy.py contract checks passed.")


if __name__ == "__main__":
    main()
