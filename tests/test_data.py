import pandas as pd

from fakenews.data import clean_and_dedupe, make_splits


def _synthetic():
    rows = []
    for i in range(100):
        rows.append(dict(title=f"fake title {i}", text=f"fake story number {i} about aliens", subject="s", date="d", label=1))
    for i in range(200):
        rows.append(dict(title=f"real title {i}", text=f"WASHINGTON (Reuters) - real story number {i} about budgets", subject="n", date="d", label=0))
    # exact duplicates within label (5 extra copies of fake 0)
    rows += [dict(rows[0]) for _ in range(5)]
    # cross-label conflict: same title/text in both labels
    rows.append(dict(title="conflict", text="same body", subject="s", date="d", label=1))
    rows.append(dict(title="conflict", text="same body", subject="n", date="d", label=0))
    # empty text row
    rows.append(dict(title="x", text="   ", subject="s", date="d", label=1))
    return pd.DataFrame(rows)


def test_dedupe_counts():
    stats = {}
    out = clean_and_dedupe(_synthetic(), stats)
    assert stats["dropped_empty_text"] == 1
    assert stats["dropped_dupes_within_label"] == 5
    assert stats["conflict_keys"] == 1
    assert stats["dropped_conflicting_label_rows"] == 2
    assert len(out) == 300
    assert out["label"].sum() == 100


def test_splits_disjoint_and_stratified():
    out = make_splits(clean_and_dedupe(_synthetic(), {}), seed=42)
    keys = {s: set(out.loc[out.split == s, "text_clean"]) for s in ("train", "val", "test")}
    assert not keys["train"] & keys["val"]
    assert not keys["train"] & keys["test"]
    assert not keys["val"] & keys["test"]
    assert len(out) == 300
    overall = out["label"].mean()
    for s in ("train", "val", "test"):
        sub = out[out.split == s]
        assert abs(sub["label"].mean() - overall) < 0.03
    assert len(out[out.split == "test"]) == 45 and len(out[out.split == "val"]) == 45
