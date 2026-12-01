"""Part 1 Task 7: Customer reviews NLP (Naive Bayes vs Linear SVM disagreements).

Owner: Person 3 — Segmentation & NLP
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def run_reviews_nlp(reviews_dir: str | Path) -> dict[str, Any]:
    """Train NB & LinearSVC on reviews_labelled.csv and extract >=5 disagreements.

    Returns:
        {
            "review_disagreements": [
                {"review_id": str, "nb_pred": str, "svm_pred": str, "why": str},
                ...
            ]
        }
    """
    raise NotImplementedError("Person 3 TODO: implement Task 7 Naive Bayes vs Linear SVM comparison.")
