"""Predict with the saved best model:  python -m fakenews.predict --text "..." | --csv file.csv"""
from __future__ import annotations

import argparse

import joblib
import pandas as pd

from . import config
from .evaluate import score_vector
from .preprocess import prepare_document


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text")
    ap.add_argument("--title", default="")
    ap.add_argument("--csv", help="CSV with a 'text' column (optional 'title')")
    ap.add_argument("--model", default=str(config.MODELS_DIR / "best_model.joblib"))
    a = ap.parse_args(argv)
    if not a.text and not a.csv:
        ap.error("provide --text or --csv")

    art = joblib.load(a.model)
    pipe = art["pipeline"]
    if a.csv:
        df = pd.read_csv(a.csv, dtype=str, keep_default_na=False)
        titles = df["title"] if "title" in df.columns else [""] * len(df)
        texts = df["text"]
    else:
        titles, texts = [a.title], [a.text]
    docs = [prepare_document(t, x, art["doc_mode"], art["full_clean"]) for t, x in zip(titles, texts)]
    clf = pipe.named_steps["clf"]
    X = pipe.named_steps["feat"].transform(docs)  # transform once; reuse for label and score
    pred = clf.predict(X)
    score = score_vector(clf, X)  # predict_proba[:,1] if available else decision_function
    for i, (p, s) in enumerate(zip(pred, score)):
        print(f"{i}\t{config.LABEL_NAMES[int(p)]}\tscore={s:.4f}\t(higher = more likely Fake)")


if __name__ == "__main__":
    main()
