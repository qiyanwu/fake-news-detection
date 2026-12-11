"""Classifier factories."""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from . import config
from .features import NONNEG_SPARSE


def build_classifier(name: str):
    if name == "logreg":
        return LogisticRegression(C=4, solver="liblinear", class_weight="balanced",
                                  max_iter=2000, random_state=config.SEED)
    if name == "linsvc":
        return LinearSVC(C=0.5, class_weight="balanced", random_state=config.SEED)
    if name == "cnb":
        return ComplementNB(alpha=0.3)
    raise ValueError(name)


def classifiers_for(rep_name: str) -> list[str]:
    out = ["logreg", "linsvc"]
    if rep_name in NONNEG_SPARSE:
        out.append("cnb")
    return out
