"""Run all experiments:  python -m fakenews.run_experiments [--quick] [--with-embeddings]"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import classification_report

from . import config
from .data import clean_and_dedupe, load_raw, make_splits, subsample_quick
from .evaluate import (compute_metrics, save_confusion_png, score_vector, top_contributions,
                       top_features, wilson_ci, write_summary_md)
from .features import build_representation, representation_names
from .models import build_classifier, classifiers_for
from .preprocess import basic_clean, build_document, clean_field, prepare_from_clean

TEMPORAL_CUTOFF = pd.Timestamp("2017-07-01")

log = logging.getLogger("fakenews")


def setup_logging(results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    for h in (logging.StreamHandler(), logging.FileHandler(results_dir / "run.log", mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        root.addHandler(h)


def make_docs(df: pd.DataFrame, mode: str = "title+text", full: bool = False) -> list[str]:
    return [prepare_from_clean(t, x, mode, full) for t, x in zip(df["title_clean"], df["text_clean"])]


def make_docs_no_artifact_norm(df: pd.DataFrame, mode: str = "title+text") -> list[str]:
    """Ablation: same cleaning but with the ID2 artifact patterns switched off."""
    return [prepare_from_clean(clean_field(t, False), clean_field(x, False), mode, False)
            for t, x in zip(df["title"], df["text"])]


def run_temporal(df: pd.DataFrame, configs: list[tuple[str, str]]) -> pd.DataFrame:
    """Exp D (diagnostic, NOT used for model selection): train before cutoff, test on/after.

    `date` is used only to split; it is never a model feature.
    """
    d = pd.to_datetime(df["date"].str.strip(), errors="coerce", format="mixed")
    log.info("temporal: %d/%d dates unparsed", int(d.isna().sum()), len(d))
    pre, post = df[d.notna() & (d < TEMPORAL_CUTOFF)], df[d.notna() & (d >= TEMPORAL_CUTOFF)]
    counts = {}
    for side, part in (("train", pre), ("test", post)):
        vc = part["label"].value_counts()
        counts[side] = {"Real": int(vc.get(config.LABEL_REAL, 0)), "Fake": int(vc.get(config.LABEL_FAKE, 0))}
    log.info("temporal split at %s: pre-cutoff (train) %s, post-cutoff (test) %s",
             TEMPORAL_CUTOFF.date(), counts["train"], counts["test"])
    if min(counts["train"].values()) == 0 or min(counts["test"].values()) == 0:
        log.warning("temporal split lacks a class on one side; skipping Exp D")
        return pd.DataFrame()
    Xtr, Xte = make_docs(pre), make_docs(post)
    ytr_t, yte_t = pre["label"].values, post["label"].values
    rows = []
    for rep, cn in configs:
        feat = build_representation(rep)
        A = feat.fit_transform(Xtr, ytr_t)
        clf = build_classifier(cn).fit(A, ytr_t)
        B = feat.transform(Xte)
        m = compute_metrics(yte_t, clf.predict(B), score_vector(clf, B))
        log.info("  temporal %s+%s acc=%.4f macroF1=%.4f balAcc=%.4f", rep, cn, m["accuracy"],
                 m["macro_f1"], m["balanced_accuracy"])
        rows.append({"representation": rep, "classifier": cn,
                     "train_real": counts["train"]["Real"], "train_fake": counts["train"]["Fake"],
                     "test_real": counts["test"]["Real"], "test_fake": counts["test"]["Fake"],
                     "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                     "balanced_accuracy": m["balanced_accuracy"], "n_errors": m["n_errors"],
                     "cutoff": str(TEMPORAL_CUTOFF.date())})
    return pd.DataFrame(rows)


def make_raw_docs(df: pd.DataFrame) -> list[str]:
    """C1: no ftfy / leak strip / punctuation normalisation; only lowercase+digits."""
    return [basic_clean(build_document(t, x, "title+text")) for t, x in zip(df["title"], df["text"])]


def run_rep(rep: str, clf_names, Xtr, ytr, Xev, yev, tag: dict) -> list[dict]:
    rows = []
    t0 = time.perf_counter()
    feat = build_representation(rep)
    A = feat.fit_transform(Xtr, ytr)
    feat_s = time.perf_counter() - t0
    B = feat.transform(Xev)
    for cn in clf_names:
        clf = build_classifier(cn)
        t1 = time.perf_counter()
        clf.fit(A, ytr)
        fit_s = feat_s + (time.perf_counter() - t1)
        m = compute_metrics(yev, clf.predict(B), score_vector(clf, B))
        m.update(representation=rep, classifier=cn, feat_plus_fit_seconds=fit_s,
                 n_features=int(A.shape[1]), **tag)
        log.info("  %-16s %-7s acc=%.4f macroF1=%.4f fit=%.1fs", rep, cn, m["accuracy"], m["macro_f1"], fit_s)
        rows.append(m)
    return rows


def lead(cols: list[str], df: pd.DataFrame) -> pd.DataFrame:
    return df[cols + [c for c in df.columns if c not in cols]]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(config.DATA_DIR))
    ap.add_argument("--quick", action="store_true", help="~3000 stratified docs for a smoke run")
    ap.add_argument("--with-embeddings", action="store_true")
    ap.add_argument("--seed", type=int, default=config.SEED)
    a = ap.parse_args(argv)

    R = config.RESULTS_DIR
    setup_logging(R)
    T0 = time.perf_counter()
    random.seed(a.seed)
    np.random.seed(a.seed)
    try:  # log paths relative to the project root (no machine-specific absolute paths in run.log)
        data_dir_log = str(Path(a.data_dir).resolve().relative_to(config.PROJECT_ROOT))
    except ValueError:
        data_dir_log = "<external data dir>"
    log.info("args: %s", {**vars(a), "data_dir": data_dir_log})

    # ---- data
    raw, stats = load_raw(a.data_dir)
    df = clean_and_dedupe(raw, stats, summary_path=None)
    if a.quick:
        df = subsample_quick(df, config.QUICK_N, a.seed)
        stats["quick_mode_n"] = len(df)
        log.info("QUICK mode: using %d docs", len(df))
    # recompute final class balance if subsampled
    stats["n_used"] = len(df)
    stats["used_class_counts"] = {config.LABEL_NAMES[int(k)]: int(v) for k, v in df["label"].value_counts().items()}
    (R / "data_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    df = make_splits(df, a.seed, R / "splits.csv")
    sp = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    log.info("split sizes: %s", {k: len(v) for k, v in sp.items()})
    ytr, yva, yte = (sp[s]["label"].values for s in ("train", "val", "test"))

    docs = {s: make_docs(sp[s]) for s in sp}  # leak-stripped + minimal clean, title+text

    # ---- Exp A: representations x classifiers (val)
    log.info("== Exp A: representations x classifiers (validation)")
    rows = []
    for rep in representation_names(a.with_embeddings):
        try:
            rows += run_rep(rep, classifiers_for(rep), docs["train"], ytr, docs["val"], yva, {})
        except Exception as e:
            log.exception("representation %s failed: %s", rep, e)
    expA = pd.DataFrame(rows)
    cols = ["representation", "classifier", "accuracy", "macro_f1", "f1_fake", "precision_fake",
            "recall_fake", "balanced_accuracy", "roc_auc", "n_errors", "feat_plus_fit_seconds",
            "n_features"]
    expA = lead(cols, expA)[cols]
    expA.to_csv(R / "experiments_val.csv", index=False)

    # ---- Exp B: preprocessing ablation (tfidf_word_12 + logreg)
    log.info("== Exp B: preprocessing ablation")
    noart = {s: make_docs_no_artifact_norm(sp[s]) for s in ("train", "val")}
    variants = [  # (name, representation, classifier, docs-for-split function)
        ("leakstrip+minimal (title+text)", "tfidf_word_12", "logreg", lambda s: docs[s]),
        ("leakstrip+full_clean (title+text)", "tfidf_word_12", "logreg",
         lambda s: make_docs(sp[s], "title+text", True)),
        ("leakstrip+minimal (text only)", "tfidf_word_12", "logreg",
         lambda s: make_docs(sp[s], "text", False)),
        ("leakstrip+minimal (title only)", "tfidf_word_12", "logreg",
         lambda s: make_docs(sp[s], "title", False)),
        ("no artifact normalisation (ID2 off)", "tfidf_word_12", "logreg", lambda s: noart[s]),
        ("leakstrip+minimal (title+text)", "tfidf_char_35", "linsvc", lambda s: docs[s]),
        ("no artifact normalisation (ID2 off)", "tfidf_char_35", "linsvc", lambda s: noart[s]),
    ]
    brow = []
    for name, brep, bclf, fn in variants:
        log.info(" variant: %s [%s + %s]", name, brep, bclf)
        brow += run_rep(brep, [bclf], fn("train"), ytr, fn("val"), yva, {"variant": name})
    expB = lead(["variant", "representation", "classifier"], pd.DataFrame(brow))
    bcols = ["variant", "representation", "classifier", "accuracy", "macro_f1", "f1_fake",
             "precision_fake", "recall_fake", "balanced_accuracy", "roc_auc", "n_errors",
             "feat_plus_fit_seconds", "n_features"]
    expB = expB[bcols]
    expB.to_csv(R / "preprocessing_val.csv", index=False)

    # ---- Exp C: leakage ablation (diagnostic only)
    log.info("== Exp C: leakage ablation (diagnostics)")
    crow = []
    raw_docs = {s: make_raw_docs(sp[s]) for s in sp}
    crow += run_rep("tfidf_word_12", ["logreg"], raw_docs["train"], ytr, raw_docs["val"], yva,
                    {"variant": "C1 RAW text (no ftfy/leak strip/punct norm)"})
    crow += run_rep("tfidf_word_12", ["logreg"], docs["train"], ytr, docs["val"], yva,
                    {"variant": "C2 CLEANED text"})
    # C3 subject only
    enc = OneHotEncoder(handle_unknown="ignore")
    Str = enc.fit_transform(sp["train"][["subject"]])
    lr = LogisticRegression(C=4, solver="liblinear", class_weight="balanced", max_iter=2000,
                            random_state=a.seed).fit(Str, ytr)
    Sva = enc.transform(sp["val"][["subject"]])
    m = compute_metrics(yva, lr.predict(Sva), score_vector(lr, Sva))
    m.update(variant="C3 subject-only one-hot + logreg", n_features=int(Str.shape[1]), feat_plus_fit_seconds=float("nan"))
    crow.append(m)
    # C4 "(Reuters)" flag only
    flag = lambda d: np.asarray([["(reuters)" in t.lower()] for t in d["text"]], dtype=float)  # noqa: E731
    lr4 = LogisticRegression(C=4, solver="liblinear", class_weight="balanced",
                             random_state=a.seed).fit(flag(sp["train"]), ytr)
    Fva = flag(sp["val"])
    m = compute_metrics(yva, lr4.predict(Fva), score_vector(lr4, Fva))
    m.update(variant="C4 binary '(Reuters)' flag only", n_features=1,
             feat_plus_fit_seconds=float("nan"))
    crow.append(m)
    # C5 missing-space-after-stop flag only (raw text: a formatting artifact, not content)
    _ms = re.compile(r"[a-z]\.[A-Z]")
    flag5 = lambda d: np.asarray([[bool(_ms.search(t))] for t in d["text"]], dtype=float)  # noqa: E731
    lr5 = LogisticRegression(C=4, solver="liblinear", class_weight="balanced",
                             random_state=a.seed).fit(flag5(sp["train"]), ytr)
    F5 = flag5(sp["val"])
    m = compute_metrics(yva, lr5.predict(F5), score_vector(lr5, F5))
    m.update(variant="C5 binary missing-space-after-stop flag only (raw text)", n_features=1,
             feat_plus_fit_seconds=float("nan"))
    crow.append(m)
    expC = pd.DataFrame(crow)
    ccols = ["variant", "accuracy", "macro_f1", "f1_fake", "precision_fake", "recall_fake",
             "balanced_accuracy", "roc_auc", "n_errors", "feat_plus_fit_seconds", "n_features"]
    expC = expC[ccols]
    expC.to_csv(R / "leakage_val.csv", index=False)

    # ---- model selection (val macro-F1, accuracy tiebreak)
    best = expA.sort_values(["macro_f1", "accuracy"], ascending=False).iloc[0]
    rep, cn = best["representation"], best["classifier"]
    log.info("BEST on val: %s + %s (macroF1=%.4f acc=%.4f)", rep, cn, best["macro_f1"], best["accuracy"])

    # ---- refit on train+val, evaluate ONCE on test
    Xtrv = docs["train"] + docs["val"]
    ytrv = np.concatenate([ytr, yva])
    pipe = Pipeline([("feat", build_representation(rep)), ("clf", build_classifier(cn))])
    t0 = time.perf_counter()
    pipe.fit(Xtrv, ytrv)
    refit_s = time.perf_counter() - t0
    feat_f, clf_f = pipe.named_steps["feat"], pipe.named_steps["clf"]
    Xte = feat_f.transform(docs["test"])
    pred = clf_f.predict(Xte)
    score = score_vector(clf_f, Xte)
    tm = compute_metrics(yte, pred, score)
    n_err = int(tm.pop("n_errors"))
    tm = {k: float(v) for k, v in tm.items()}
    ci_lo, ci_hi = wilson_ci(len(yte) - n_err, len(yte))
    assert ci_lo <= tm["accuracy"] <= ci_hi
    tm.update(n_errors=n_err, accuracy_ci95_low=ci_lo, accuracy_ci95_high=ci_hi,
              ci_method="Wilson 95%",representation=rep, classifier=cn, n_train=len(Xtrv), n_test=len(yte),
              refit_seconds=refit_s, seed=a.seed, quick=bool(a.quick),
              doc_mode=config.DOC_MODE, full_clean=False)
    (R / "test_metrics.json").write_text(json.dumps(tm, indent=2), encoding="utf-8")
    (R / "classification_report_test.txt").write_text(
        classification_report(yte, pred, target_names=["Real", "Fake"], digits=4), encoding="utf-8")
    save_confusion_png(yte, pred, R / "confusion_matrix_test.png", f"Test: {rep} + {cn}")
    top_features(feat_f, clf_f, R / "top_features_best.txt")  # only the selected model

    # error analysis: cleaned title, start of the actual model input, top contributing features
    te = sp["test"].copy()
    te["pred"] = pred
    te["score"] = score
    te["model_input_200"] = [d[:200] for d in docs["test"]]
    mask = (te["pred"] != te["label"]).values
    err = te[mask].copy()
    err["top5_features"] = top_contributions(feat_f, clf_f, [d for d, k in zip(docs["test"], mask) if k], 5)
    err = err[["doc_id", "label", "pred", "score", "subject", "title_clean", "model_input_200",
               "top5_features"]]
    err.to_csv(R / "test_errors.csv", index=False)
    log.info("test errors: %d / %d", len(err), len(te))

    # ---- Exp D: temporal diagnostic (not used for selection)
    log.info("== Exp D: temporal split diagnostic (date used only to split)")
    tcfgs = [(rep, cn)]
    if (rep, cn) != ("tfidf_word_12", "logreg"):
        tcfgs.append(("tfidf_word_12", "logreg"))
    expD = run_temporal(df, tcfgs)
    if len(expD):
        expD.to_csv(R / "temporal_split.csv", index=False)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "representation": rep, "classifier": cn,
                 "doc_mode": config.DOC_MODE, "full_clean": False, "labels": config.LABEL_NAMES},
                config.MODELS_DIR / "best_model.joblib")

    total = time.perf_counter() - T0
    (R / "timing.json").write_text(json.dumps({"total_wall_clock_seconds": total,
                                               "quick": bool(a.quick)}, indent=2), encoding="utf-8")
    write_summary_md(R / "summary.md",
                     {"Exp A - representations x classifiers (validation)": expA,
                      "Exp B - preprocessing ablation (validation)": expB,
                      "Exp C - leakage ablation (diagnostic, validation)": expC,
                      "Exp D - temporal split (diagnostic, not used for selection)": expD},
                     tm, extra=f"\nSelected: {rep} + {cn}. Total wall-clock: {total:.1f}s\n")
    log.info("TEST: acc=%.4f macroF1=%.4f", tm["accuracy"], tm["macro_f1"])
    log.info("Total wall-clock: %.1fs (%.1f min)", total, total / 60)


if __name__ == "__main__":
    main()
