# Fake and Real News Detection: Report

All figures below are copied from files in `results/` (produced by `run.ps1`, seed 42) or from measured timings.

## 1. Result headline

Held-out test set: 3,748 articles (15% stratified split, evaluated once after model selection on the validation set). Values rounded to 4 decimals; full precision is in `results/test_metrics.json`.

| Metric | Value |
|---|---|
| **Accuracy** | **0.9976** (9 errors in 3,748), 95% Wilson CI 0.9954 to 0.9987 |
| Macro-F1 | 0.9956 |
| F1 (fake class) | 0.9926 |
| Precision (fake) | 0.9967 |
| Recall (fake) | 0.9885 |
| Balanced accuracy | 0.9939 |
| ROC-AUC | 0.9999 |

Selected configuration: word 1-2 gram plus character 3-5 gram TF-IDF (`tfidf_word_char`) + LinearSVC, title+text input. Source: `results/test_metrics.json`.

Harder check (diagnostic, not used for selection): training on articles dated before 2017-07-01 and testing on later ones gives accuracy 0.9968, macro-F1 0.9878, balanced accuracy 0.9944 (44 errors) for the selected configuration. The test side is imbalanced (12,625 Real, 959 Fake), so macro-F1 and balanced accuracy are the more informative figures. Source: `results/temporal_split.csv`.

Caution: this score is very high and the data has known artifacts (see sections 3 and 7). It should be read as performance on this dataset, not as a general fake-news detector.

## 2. Data and preprocessing

Counts from `results/data_summary.json`:

- Raw rows: Fake.csv 7,787, True.csv 21,417.
- 3,731 Fake rows were empty (no title, no text) and dropped. 1 True row with empty text was dropped.
- 221 duplicates within a label were dropped. 0 cross-label conflicts were found.
- 269 further duplicates were dropped on cleaned text.
- Final: 24,982 articles, Real 20,926 and Fake 4,056 (Fake fraction 0.1624). The classes are imbalanced, so I report macro-F1, balanced accuracy and ROC-AUC alongside accuracy, and use `class_weight="balanced"`.
- Split (after dedupe, stratified): train 17,486 / val 3,748 / test 3,748. The final model is refit on train+val (21,234) before the single test evaluation.

Preprocessing steps: mojibake repair (ftfy), identical apostrophe/quote normalisation for both classes, removal of the Reuters dateline, `reuters` tokens, URLs, @handles and trailing image-credit boilerplate, and dropping the `subject` and `date` columns from model input. After a tech-lead review, three more class-linked formatting artifacts were normalised: a missing space after a full stop (in 98.5% of Fake vs 0.9% of Real documents in an ad-hoc probe), spaced hyphens, and bracketed all-caps tags such as "(VIDEO)" in titles. The probe figures are not in `results/`, so treat them as indicative.

## 3. Leakage analysis

Diagnostics on the validation set (`results/leakage_val.csv`, TF-IDF word 1-2 grams + logistic regression unless noted):

| Variant | Accuracy | Macro-F1 |
|---|---|---|
| C1 raw text (no ftfy, no leak stripping, no punctuation normalisation) | 0.9981 | 0.9966 |
| C2 cleaned text (main pipeline) | 0.9952 | 0.9912 |
| C3 `subject` column only | 1.0000 | 1.0000 |
| C4 single binary "(Reuters)" flag | 0.9920 | 0.9856 |
| C5 single binary "missing space after full stop" flag (raw text) | 0.9888 | 0.9798 |

Interpretation: the `subject` column alone separates the classes perfectly, so it was excluded. A single "(Reuters)" flag or a single missing-space flag each reach about 0.99 accuracy, so source signatures and formatting quirks are very strong shortcuts. Cleaning lowers the validation score slightly (C1 vs C2), which indicates some of the raw score came from artifacts. The top features now mostly look like content and house style (Real: "said", "president donald", "u.s."; Fake: "just", "president obama", "gop", "watch", "getty"), but publisher style is still being learned, so residual dataset artifacts probably remain and the high test score likely overstates real-world performance.

## 4. Text representations compared

Validation set, accuracy / macro-F1 (`results/experiments_val.csv`):

| Representation | LogReg | LinearSVC | ComplementNB |
|---|---|---|---|
| bow_word | 0.9939 / 0.9887 | 0.9939 / 0.9887 | 0.9699 / 0.9473 |
| tfidf_word_12 | 0.9952 / 0.9912 | 0.9968 / 0.9941 | 0.9832 / 0.9700 |
| tfidf_char_35 | 0.9957 / 0.9921 | 0.9973 / 0.9951 | 0.9771 / 0.9572 |
| tfidf_word_char | 0.9963 / 0.9931 | 0.9973 / 0.9951 | 0.9832 / 0.9693 |
| lsa_300 | 0.9971 / 0.9946 | 0.9971 / 0.9946 | n/a |

Values are rounded to 4 decimals; full precision and error counts (`n_errors`) are in `results/experiments_val.csv`. SBERT embeddings were not run (`--with-embeddings` was off).

Preprocessing ablation (validation, `results/preprocessing_val.csv`):

| Variant | Config | Accuracy | Macro-F1 | Errors |
|---|---|---|---|---|
| minimal clean, title+text | word_12 + logreg | 0.9952 | 0.9912 | 18 |
| full clean (stopwords removed), title+text | word_12 + logreg | 0.9947 | 0.9902 | 20 |
| minimal clean, text only | word_12 + logreg | 0.9944 | 0.9897 | 21 |
| minimal clean, title only | word_12 + logreg | 0.9576 | 0.9245 | 159 |
| artifact normalisation off | word_12 + logreg | 0.9952 | 0.9912 | 18 |
| minimal clean, title+text | char_35 + linsvc | 0.9973 | 0.9951 | 10 |
| artifact normalisation off | char_35 + linsvc | 0.9984 | 0.9971 | 6 |

Differences among the word-model variants are a few documents and not meaningful. The title alone is clearly weaker than title+text. For the character model, switching the new artifact normalisation off scored slightly better (6 vs 10 errors), so the normalisation did not improve validation accuracy; it was kept because it removes class-linked formatting cues, which makes the result more defensible rather than higher.

## 5. Model choice

Several configurations are effectively tied on validation: `tfidf_char_35` and `tfidf_word_char` with LinearSVC both make 10 errors (macro-F1 0.995085 vs 0.995092), and `lsa_300` makes 11. `tfidf_word_char` + LinearSVC was selected by the macro-F1 rule, but the gap is a fraction of one document, so the choice among the top few is not statistically meaningful. What the table does show is that linear models on TF-IDF features (or their LSA projection) clearly beat plain bag-of-words and ComplementNB, and LinearSVC is slightly better than logistic regression. Linear models are also fast to train and their top features can be inspected, which is how the leakage issues above were found. Hyperparameters were fixed, not tuned per representation.

## 6. Error analysis

The model made 9 errors on the test set (`results/test_errors.csv`, `results/confusion_matrix_test.png`): 7 fake articles predicted real and 2 real articles predicted fake. All 7 missed fake articles have `subject` = News and read as sober, news-style headlines (for example "Boy Scouts Forced To Apologize On Trump s Behalf"); the 2 false alarms are Reuters-style items ("Instant View: Reaction to disbanding of Trump business councils", "Highlights of interview with Trump"). The CSV also lists the cleaned title, the first 200 characters of the model input and the top 5 contributing features per error. The mix suggests the model relies partly on publisher style, so it will tend to miss fake items written in wire style.

Limitations: hyperparameters are fixed; the model likely learns publisher style (Reuters versus other outlets); the dataset covers roughly 2016 to 2017 US political news only. A reviewer's probe also found 29 of 3,750 test articles shared a cleaned title with a training article in the earlier split; this was not re-measured on the current split.

## 7. Improvements with more time

- Cross-validated hyperparameter search.
- Fine-tune a transformer (DistilBERT or RoBERTa) and run the SBERT embedding option.
- Near-duplicate detection (MinHash) before splitting.
- A date- or topic-based split (train on earlier articles, test on later) to measure generalisation.
- Evaluate on a different fake-news dataset (out-of-distribution).
- Probability calibration.
- Strip more boilerplate and source signatures; remove the residual full-stop and contraction formatting artifacts and re-run.
- Stylometric features and a model card.

## 8. Time spent

About 70 minutes of elapsed wall-clock time, taken from file timestamps: the task archive was downloaded at 14:10 on 2026-12-10, the first project file was written at 14:14, and the last report edit was at 15:18 the same day. Almost all of this was autonomous AI work (planning, coding, two full pipeline runs, one review pass, one round of fixes, and report drafting). Time the author spent reading the brief beforehand or reviewing the output afterwards was not measured and is not included.

## 9. AI tools used

The whole solution was produced with AI assistance. Nothing was written without it.

Tool: Claude Code (Anthropic's Claude, in the Claude desktop app, Code tab). The coordinating session ran on Claude Sonnet 5.5 and delegated work to four sub-agents:

| Step | Model | How it helped |
|---|---|---|
| 1. Planning | Claude Opus | Read the brief and a data preview, then wrote the implementation plan: project layout, experiment design (representations, classifiers, leakage and preprocessing ablations), setup scripts, and the risks it found (empty rows, class imbalance, Reuters dateline and apostrophe-style leakage). |
| 2. Build | Claude Sonnet | Implemented the plan: all modules in `fakenews/`, tests, `setup.ps1` / `setup.sh` / `run.ps1` / `run.sh`, README; ran the tests and the full pipeline; found and worked around the Windows long-path venv failure. |
| 3. Review | Claude Opus (independent, read-only) | Reviewed the build against the brief. Findings: unbounded dependencies, class-linked formatting artifacts, no confidence interval, no temporal generalisation test, README and report gaps. |
| 4. Fixes | Claude Sonnet | Applied the review items, re-ran the tests and the full pipeline. |
| 5. Report | Claude (coordinating session) | Drafted this report. Every number was checked against `results/*.json` and `results/*.csv`; figures not found there are labelled as such. |

What the AI did not do: it did not choose the task, it did not decide what to submit, and it did not push anything to GitHub (git was not installed on the machine used). All reported results come from running the code locally; none were estimated. The reviewer probe figures quoted in section 2 are the one exception: they came from a throwaway script and are not in `results/`.

The code and results contain no automatic AI markers (no co-author trailers or generated-by comments), so this section is the only record.

## 10. Time estimates

| Stage | Estimate |
|---|---|
| Set up the project | 162 s, timed by hand in an earlier session (venv at `C:\fn-venv`, Windows, Python 3.12); not re-measured after the dependency bounds were added |
| Implement the solution | About 70 minutes elapsed with AI assistance (see section 8); includes two full pipeline runs. Without AI this would take longer, but I have no measurement for that. |
| Run the solution | `-Quick`: 160.3 s (from the run log). Full run: 933.4 s (`results/timing.json`) |

Timings come from one machine and will vary with hardware.
