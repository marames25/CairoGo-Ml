# CairoGo Team Submission (Pack v06)

- **Private GitHub Repository:** https://github.com/<your-org-or-user>/<your-private-repo> *(replace with your real private repo URL)*
- **Team Leader ID:** `20230006` *(replace placeholder IDs in `team.csv` with your real 8-digit IDs; leader's last 4 digits mod 25 must equal 6)*

## Final Model & Decision Policy Summary

- **Prediction Model:** TODO — document final chosen model (e.g., calibrated `HistGradientBoostingClassifier`), key request-time features, and repairs applied in `predict.py`.
- **Decision Policy:** TODO — document `proposed` decision policy in `policy.py`, how it respects capacity (`<= floor(0.15 * N)`) and budget (`<= 3 * N` EGP), and key validation findings.
- **Operational Recommendation:** TODO — 1–2 sentences for Operations based on your holdout/segment/calibration findings.

## Member Task Breakdown

*(Update with real student names/IDs — every member participates in Parts 1–2 ML tasks.)*

- **Person 1 — Data Audit (`20230006`):** Part 1 Task 1 (join loss, unit shift, leakage, confounding) & Task 2 (missingness/MNAR) in `src/audit.py`.
- **Person 2 — Predictive Modeling (`20230001`):** Part 1 Task 3 (model comparison), Task 3b (`holdout_predictions.csv`), and Part 2 validation calibration & uncertainty interval in `src/modeling.py`.
- **Person 3 — Segmentation & NLP (`20230002`):** Part 1 Task 4 (`segments.csv`, K-means), Task 7 (Naive Bayes vs Linear SVM), and Part 2 segment-informed vs segment-free policy & zone-type miss analysis in `src/segmentation.py` and `src/reviews_nlp.py`.
- **Person 4 — Local-k & Decision Policy (`20230003`):** Part 1 Task 5 (Local-k research in `src/local_k.py`), Part 2 (`build_history.py`, `policy.py`, `decisions.csv`, baseline comparisons in `src/decision_baselines.py`), and contract/robustness verification.
- **Person 5 — Recent Data & Deployment (`20230004`):** Part 1 Task 6 (recent period shift diagnosis & repair in `src/features.py`), Task 8 (`predict.py`), and Part 3 (FastAPI `service/`, Docker, Streamlit `dashboard/`).
