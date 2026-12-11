"""Loading, cleaning, de-duplication and splitting."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .preprocess import clean_field

log = logging.getLogger(__name__)


def load_raw(data_dir: Path | str = config.DATA_DIR) -> tuple[pd.DataFrame, dict]:
    data_dir = Path(data_dir)
    frames, stats = [], {"raw_rows": {}, "dropped_empty_title_and_text": {}, "empty_text_rows": {}}
    for fname, label in (("Fake.csv", config.LABEL_FAKE), ("True.csv", config.LABEL_REAL)):
        path = data_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Copy Fake.csv and True.csv into {data_dir}.")
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        n_raw = len(df)
        for col in ("title", "text", "subject", "date"):
            if col not in df.columns:
                df[col] = ""
        empty_both = (df["title"].str.strip() == "") & (df["text"].str.strip() == "")
        df = df[~empty_both]
        n_empty_text = int((df["text"].str.strip() == "").sum())
        log.info("%s: raw rows=%d, dropped (empty title+text)=%d, remaining rows with empty text=%d",
                 fname, n_raw, int(empty_both.sum()), n_empty_text)
        stats["raw_rows"][fname] = n_raw
        stats["dropped_empty_title_and_text"][fname] = int(empty_both.sum())
        stats["empty_text_rows"][fname] = n_empty_text
        df = df.assign(label=label, source=fname)
        frames.append(df[["title", "text", "subject", "date", "label", "source"]])
    return pd.concat(frames, ignore_index=True), stats


def clean_and_dedupe(df: pd.DataFrame, stats: dict | None = None,
                     summary_path: Path | None = None) -> pd.DataFrame:
    stats = stats if stats is not None else {}
    df = df.copy()
    for c in ("title", "text"):
        df[c] = df[c].fillna("").str.strip()
    n0 = len(df)
    df = df[df["text"] != ""].copy()
    stats["n_after_load"] = n0
    stats["dropped_empty_text"] = n0 - len(df)

    df["title_clean"] = df["title"].map(clean_field)
    df["text_clean"] = df["text"].map(clean_field)
    df["key"] = (df["title"].str.lower() + "||" + df["text"].str.lower())

    # 1) exact duplicates within label
    n = len(df)
    df = df.drop_duplicates(subset=["key", "label"], keep="first")
    stats["dropped_dupes_within_label"] = n - len(df)

    # 2) keys with conflicting labels: drop all copies
    nl = df.groupby("key")["label"].nunique()
    conflict_keys = set(nl[nl > 1].index)
    n = len(df)
    df = df[~df["key"].isin(conflict_keys)]
    stats["conflict_keys"] = len(conflict_keys)
    stats["dropped_conflicting_label_rows"] = n - len(df)
    if conflict_keys:
        log.warning("%d keys appear with both labels; dropped all copies", len(conflict_keys))

    # 3) dedupe on cleaned text alone
    n = len(df)
    df["_tk"] = df["text_clean"].str.lower()
    tl = df.groupby("_tk")["label"].nunique()
    xl = set(tl[tl > 1].index)
    df = df[~df["_tk"].isin(xl)]
    stats["dropped_text_clean_cross_label_rows"] = n - len(df)
    n = len(df)
    df = df.drop_duplicates(subset=["_tk"], keep="first").drop(columns="_tk")
    stats["dropped_text_clean_dupes"] = n - len(df)

    df = df.drop(columns="key").reset_index(drop=True)
    df.insert(0, "doc_id", range(len(df)))
    stats["n_final"] = len(df)
    vc = df["label"].value_counts().to_dict()
    stats["final_class_counts"] = {config.LABEL_NAMES[int(k)]: int(v) for k, v in vc.items()}
    stats["final_fake_fraction"] = float(df["label"].mean())
    for k, v in stats.items():
        log.info("data: %s = %s", k, v)
    if summary_path:
        Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
        Path(summary_path).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return df


def make_splits(df: pd.DataFrame, seed: int = config.SEED,
                out_path: Path | None = None) -> pd.DataFrame:
    """Stratified 70/15/15 split (after dedupe). Adds a 'split' column."""
    idx = df["doc_id"].values
    y = df["label"].values
    tr_val, te = train_test_split(idx, test_size=config.TEST_SIZE, stratify=y, random_state=seed)
    y_trv = df.set_index("doc_id").loc[tr_val, "label"].values
    rel_val = config.VAL_SIZE / (1.0 - config.TEST_SIZE)
    tr, va = train_test_split(tr_val, test_size=rel_val, stratify=y_trv, random_state=seed)
    split = pd.Series("train", index=df["doc_id"].values)
    split.loc[va] = "val"
    split.loc[te] = "test"
    out = df.copy()
    out["split"] = split.loc[out["doc_id"].values].values
    keys = {s: set(out.loc[out["split"] == s, "text_clean"].str.lower()) for s in ("train", "val", "test")}
    assert not (keys["train"] & keys["val"]), "train/val overlap"
    assert not (keys["train"] & keys["test"]), "train/test overlap"
    assert not (keys["val"] & keys["test"]), "val/test overlap"
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        out[["doc_id", "label", "split"]].to_csv(out_path, index=False)
    return out


def subsample_quick(df: pd.DataFrame, n: int = config.QUICK_N, seed: int = config.SEED) -> pd.DataFrame:
    if len(df) <= n:
        return df
    sub, _ = train_test_split(df, train_size=n, stratify=df["label"], random_state=seed)
    return sub.reset_index(drop=True)
