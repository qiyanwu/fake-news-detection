# Fake News Detection

## Overview
Binary classifier (Real vs Fake news) on the Fake.csv / True.csv dataset. The project compares text
representations (bag-of-words, word/char TF-IDF, LSA, optional sentence embeddings), standard
preprocessing, and explicitly measures dataset leakage (datelines such as "(Reuters)", `subject`, encoding artefacts).

## Quickstart
`data/raw/*.csv` are gitignored: you must supply `True.csv` and `Fake.csv` from the project brief
(setup copies them from `<dir>` into `data/raw/`).

Windows (PowerShell), three commands:
```
powershell -ExecutionPolicy Bypass -File setup.ps1 -DataDir <dir containing True.csv and Fake.csv>
powershell -ExecutionPolicy Bypass -File run.ps1            # full run
powershell -ExecutionPolicy Bypass -File run.ps1 -Quick     # ~3000-doc smoke run
```
Linux / macOS:
```
bash setup.sh <dir containing True.csv and Fake.csv>
bash run.sh              # full run;  bash run.sh --quick  for the smoke run
```
Debian/Ubuntu need the `python3-venv` package (`sudo apt install python3-venv`) before `setup.sh`.
Optional embeddings: add `-WithEmbeddings` (setup and run) / `--with-embeddings`.
Setup never installs Python; it needs Python 3.10-3.12 already present.

Tested versions (Python 3.12.10): pandas 3.1.2, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.10.0,
ftfy 6.3.1, matplotlib 3.11.2, joblib 1.6.0, pytest 9.2.0. `requirements.txt` pins upper bounds
(scikit-learn < 1.12 because `solver="liblinear"` is deprecated in 1.10 and removed in 1.12).

## Data
`Fake.csv` and `True.csv` (columns title,text,subject,date) go in `data/raw/`. They are not committed.
Known quirks handled: empty rows in Fake.csv, multiline quoted fields, apostrophes replaced by spaces in Fake
vs mojibake in True, Reuters datelines, leading spaces in titles. `subject` and `date` are never model input.

## Layout
`fakenews/` (config, data, preprocess, features, models, evaluate, run_experiments, predict), `tests/`,
`results/` (outputs), `models/` (saved model), `setup.*`, `run.*`, `report.md`.

## Pipeline
Load -> clean (ftfy, punctuation normalisation, leak stripping) -> de-duplicate (also drops cross-label conflicts) ->
stratified 70/15/15 split (seed 42).
- Exp A: representations x classifiers, fit on train, scored on validation.
- Exp B: preprocessing ablation (title+text / full clean / text only / title only / artifact normalisation off;
  artifact on/off also for tfidf_char_35 + linsvc).
- Exp C: leakage diagnostics (raw vs cleaned, subject-only, "(Reuters)" flag, missing-space-after-stop flag).
- Exp D: temporal diagnostic (train before 2017-07-01, test on/after; never used for model selection;
  `date` is only used to split).
Cleaning also normalises class-specific formatting artifacts (missing space after a full stop, spaced " - ",
bracketed all-caps tags such as "(VIDEO)"). Best config by validation macro-F1 is refit on train+val and
evaluated once on test; test accuracy is reported with a Wilson 95% interval.

## Outputs (`results/`)
`data_summary.json`, `splits.csv`, `experiments_val.csv`, `preprocessing_val.csv`, `leakage_val.csv`,
`test_metrics.json`, `classification_report_test.txt`, `confusion_matrix_test.png`, `top_features_best.txt`,
`temporal_split.csv`, `test_errors.csv` (cleaned title, first 200 chars of model input, top-5 features), `summary.md`, `timing.json`, `run.log`; model in `models/best_model.joblib`.

## Predicting
Windows (the venv may live elsewhere, see `-VenvDir` / `.venvpath`):
```
.venv\Scripts\python -m fakenews.predict --text "Some article text" --title "Headline"
.venv\Scripts\python -m fakenews.predict --csv articles.csv
```
Linux / macOS:
```
.venv/bin/python -m fakenews.predict --text "Some article text"
```

## Runtime
Measured on one Windows machine (Python 3.12): setup 162 s (venv at `C:\fn-venv`), `-Quick` run 160.3 s,
full run 933.4 s (results/timing.json; setup time not re-measured since the earlier measurement). Expect variation by hardware.

## Troubleshooting
- No Python found: install 3.10-3.12 yourself; scripts do not install it.
- pip path-length errors: `setup.ps1 -VenvDir C:\fn-venv` (run.ps1 finds it via `.venvpath`).
- Missing CSVs: pass `-DataDir` or copy into `data/raw/`.
- Execution policy: use `powershell -ExecutionPolicy Bypass -File ...`.
