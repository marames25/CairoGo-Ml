"""CairoGo V4 reproducible predictor (contract: PREDICT_CONTRACT.md).

Owner: Person 5 — Recent Data & Deployment
Usage:
    python predict.py --input in.csv --output out.csv

Constraints:
    - Reads ONLY saved model/config artifacts inside this folder (no raw pack CSVs, no internet).
    - Applies zone-name & unit-shift repairs inside prediction pipeline.
    - Handles unseen customers/drivers/categories and missing values.
    - Outputs exact columns: trip_id,p_fail with finite p_fail in [0, 1].
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARTIFACTS_DIR = HERE / "artifacts"


def predict_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Score a DataFrame with holdout_inputs.csv columns and return trip_id, p_fail."""
    # Person 5 TODO:
    # 1. Load artifacts/model_bundle.joblib, artifacts/zones_lookup.json, artifacts/entity_priors.json.
    # 2. Call src.features.build_features(df, zones_lookup, entity_priors).
    # 3. Run model.predict_proba(...)[:, 1], clip to [0.0, 1.0], handle NaNs safely.
    # 4. Return pd.DataFrame({"trip_id": df["trip_id"], "p_fail": p_fail}).
    raise NotImplementedError("Person 5 TODO: implement predict_dataframe using artifacts/ and src/features.py.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score CairoGo ride requests for failure probability.")
    parser.add_argument("--input", required=True, help="Path to input CSV with holdout_inputs.csv columns.")
    parser.add_argument("--output", required=True, help="Path to write trip_id,p_fail CSV.")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    out = predict_dataframe(df)
    out["p_fail"] = np.clip(out["p_fail"].astype(float), 0.0, 1.0)
    out.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
