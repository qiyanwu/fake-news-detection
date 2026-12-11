"""Metrics, plots, feature inspection, summary writer."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,  # noqa: E402
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import FeatureUnion, Pipeline  # noqa: E402


def score_vector(clf, X) -> np.ndarray:
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return clf.decision_function(X)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def compute_metrics(y_true, y_pred, y_score) -> dict:
    y_true_a, y_pred_a = np.asarray(y_true), np.asarray(y_pred)
    return {
        "n_errors": int((y_true_a != y_pred_a).sum()),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "f1_fake": f1_score(y_true, y_pred, pos_label=1),
        "precision_fake": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_fake": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_score) if len(set(y_true)) > 1 else float("nan"),
    }


def save_confusion_png(y_true, y_pred, path: Path, title: str = "") -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Real", "Fake"])
    ax.set_yticks([0, 1], ["Real", "Fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _feature_names(feat):
    if isinstance(feat, Pipeline):
        return None
    if isinstance(feat, FeatureUnion):
        return list(feat.get_feature_names_out())
    return list(feat.get_feature_names_out())


def top_features(feat, clf, path: Path, k: int = 30) -> bool:
    """Write top features per class for linear models. Returns False if n/a."""
    if not hasattr(clf, "coef_"):
        return False
    try:
        names = _feature_names(feat)
    except Exception:
        names = None
    if names is None or len(names) != clf.coef_.shape[1]:
        return False
    coef = clf.coef_.ravel()
    order = np.argsort(coef)
    lines = ["== Top features -> FAKE (positive weight) =="]
    lines += [f"{names[i]}\t{coef[i]:.4f}" for i in order[::-1][:k]]
    lines += ["", "== Top features -> REAL (negative weight) =="]
    lines += [f"{names[i]}\t{coef[i]:.4f}" for i in order[:k]]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return True


def top_contributions(feat, clf, docs, k: int = 5) -> list[str]:
    """Per document: top-k features by |coef x feature value| from the test-time transform.

    Returns "name:+0.123; ..." strings (sign = pushes toward Fake if positive). Empty strings when the
    model is not linear or the representation has no feature names.
    """
    if not hasattr(clf, "coef_"):
        return [""] * len(docs)
    try:
        names = _feature_names(feat)
    except Exception:
        names = None
    coef = clf.coef_.ravel()
    if names is None or len(names) != len(coef):
        return [""] * len(docs)
    X = sparse.csr_matrix(feat.transform(docs))
    out = []
    for i in range(X.shape[0]):
        row = X.getrow(i)
        contrib = row.data * coef[row.indices]
        top = np.argsort(-np.abs(contrib))[:k]
        out.append("; ".join(f"{names[row.indices[j]]}:{contrib[j]:+.3f}" for j in top))
    return out


def _md_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_(none)_\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out) + "\n"


def write_summary_md(path: Path, tables: dict[str, pd.DataFrame], test_metrics: dict | None,
                     extra: str = "") -> None:
    parts = ["# Experiment summary (auto-generated)\n"]
    if test_metrics:
        parts.append("## Test set (evaluated once)\n")
        parts.append("```\n" + "\n".join(f"{k}: {v}" for k, v in test_metrics.items()) + "\n```\n")
    for title, df in tables.items():
        parts.append(f"## {title}\n")
        parts.append(_md_table(df))
    if extra:
        parts.append(extra)
    Path(path).write_text("\n".join(parts), encoding="utf-8")
