# CairoGo Team Project (Private Repository)

> **Academic Integrity Rule:** Keep this GitHub repository **private** and shared only with your 5 teammates. Never commit raw datasets (`trips.csv`, `recent_labelled.csv`, `holdout_inputs.csv`, `reviews_labelled.csv`, etc.) or `.zip` archives.

## 1. Environment Setup

The staff grader and `team_submission/service/Dockerfile` use **Python 3.13** with the exact pinned versions in `team_submission/service/requirements.txt`. Train and save `model_bundle.joblib` in Python 3.13 so serialized models load cleanly in Docker and grading.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements-dev.txt
```

## 2. Local Data Placement (Gitignored)

Place your unzipped team pack (`CairoGo_pack_v06`) and `reviews/` (from `CairoGo_common/reviews/`) inside `data/` (already in `.gitignore`):

```text
CairoGo-Ml/
└── data/
    ├── CairoGo_pack_v06/
    └── reviews/
```

*(Alternatively, pass `--pack` and `--reviews` paths directly to `scripts/run_pipeline.py`.)*

## 3. Team Ownership & Branches

Work on your feature branch and merge to `main` via Pull Request. Each person owns separate files and separate `results.json` keys to avoid merge conflicts.

| Member | Branch | Owned Files | Tasks & Deliverables |
|---|---|---|---|
| **Person 1 — Data Audit** | `feat/data-audit` | `src/audit.py`, `src/features.py` (`repair_requests`, `build_zones_lookup`) | Part 1 Task 1 (Join loss, Unit shift, Leakage, Confounding) + Task 2 (Missingness) -> `join`, `shift`, `leakage`, `confounding`, `mnar` in `results.json` + shared `repair_requests` |
| **Person 2 — Predictive Modeling** | `feat/predictive-modeling` | `src/modeling.py` | Part 1 Task 3 (Compare models) + Task 3b (`holdout_predictions.csv`, `self_reported_holdout_recall`) + Part 2 `calibration` & `uncertainty` |
| **Person 3 — Segmentation & NLP** | `feat/segmentation-nlp` | `src/segmentation.py`, `src/reviews_nlp.py` | Part 1 Task 4 (`segments.csv`, K-means) + Task 7 (NB vs SVM) + Part 2 `segments_analysis` & `error_by_group` |
| **Person 4 — Local-k & Decision Policy** | `feat/localk-policy` | `src/local_k.py`, `src/decision_baselines.py`, `build_history.py`, `policy.py`, `scripts/verify_contracts.py` | Part 1 Task 5 (Local-k) + Part 2 `policy.py`, `customer_history.csv`, `decisions.csv`, `public_holdout` baselines + reproducibility/robustness checks |
| **Person 5 — Recent Data & Deployment** | `feat/recent-deployment` | `src/features.py` (`build_features`, `evaluate_recent_repair`), `predict.py`, `artifacts/`, `service/`, `dashboard/` | Part 1 Task 6 (Recent period shift & evaluation) + Task 8 (`predict.py`) + Part 3 (FastAPI, Docker, Streamlit Dashboard + `dashboard.png`) |

*(Shared integration: update `team_submission/team.csv`, `team_submission/README.md`, and `team_submission/team_analysis.ipynb` before final packaging.)*

## 4. Merge Order & Running Commands

1. **Person 1 (`feat/data-audit`)** and **Person 5 (`src/features.py`)** align on zone-name & unit-shift repairs first so `modeling.py`, `local_k.py`, and `predict.py` share exact repairs.
2. Run a specific person's step or the full pipeline:
   ```bash
   python scripts/run_pipeline.py --pack data/CairoGo_pack_v06 --reviews data/reviews --only audit
   python scripts/run_pipeline.py --pack data/CairoGo_pack_v06 --reviews data/reviews --only all
   ```
3. Run reproducibility & robustness contract checks (Person 4):
   ```bash
   python scripts/verify_contracts.py --pack data/CairoGo_pack_v06
   ```
4. Build Docker & test API (Person 5):
   ```bash
   docker build -f team_submission/service/Dockerfile -t cairogo-ml team_submission
   docker run --rm -p 8000:8000 cairogo-ml
   python team_submission/service/test_request.py http://127.0.0.1:8000 data/CairoGo_pack_v06/holdout_inputs.csv
   ```
5. Package & validate submission ZIP:
   ```bash
   python scripts/package_zip.py --pack data/CairoGo_pack_v06
   ```
