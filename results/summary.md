# Experiment summary (auto-generated)

## Test set (evaluated once)

```
accuracy: 0.9975987193169691
macro_f1: 0.9955739712455087
f1_fake: 0.9925803792250618
precision_fake: 0.9966887417218543
recall_fake: 0.9885057471264368
balanced_accuracy: 0.993934300769335
roc_auc: 0.9999387963597958
n_errors: 9
accuracy_ci95_low: 0.995442274149519
accuracy_ci95_high: 0.9987361581169178
ci_method: Wilson 95%
representation: tfidf_word_char
classifier: linsvc
n_train: 21234
n_test: 3748
refit_seconds: 100.98043219999818
seed: 42
quick: False
doc_mode: title+text
full_clean: False
```

## Exp A - representations x classifiers (validation)

| representation | classifier | accuracy | macro_f1 | f1_fake | precision_fake | recall_fake | balanced_accuracy | roc_auc | n_errors | feat_plus_fit_seconds | n_features |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bow_word | logreg | 0.9939 | 0.9887 | 0.9810 | 0.9851 | 0.9770 | 0.9871 | 0.9992 | 23 | 7.9938 | 31114 |
| bow_word | linsvc | 0.9939 | 0.9887 | 0.9810 | 0.9851 | 0.9770 | 0.9871 | 0.9992 | 23 | 6.8409 | 31114 |
| bow_word | cnb | 0.9699 | 0.9473 | 0.9127 | 0.8603 | 0.9720 | 0.9707 | 0.9917 | 113 | 6.0272 | 31114 |
| tfidf_word_12 | logreg | 0.9952 | 0.9912 | 0.9852 | 0.9820 | 0.9885 | 0.9925 | 0.9996 | 18 | 25.1106 | 100000 |
| tfidf_word_12 | linsvc | 0.9968 | 0.9941 | 0.9901 | 0.9885 | 0.9918 | 0.9948 | 0.9998 | 12 | 24.2053 | 100000 |
| tfidf_word_12 | cnb | 0.9832 | 0.9700 | 0.9501 | 0.9160 | 0.9868 | 0.9847 | 0.9978 | 63 | 23.9150 | 100000 |
| tfidf_char_35 | logreg | 0.9957 | 0.9921 | 0.9868 | 0.9868 | 0.9868 | 0.9921 | 0.9996 | 16 | 68.5598 | 122461 |
| tfidf_char_35 | linsvc | 0.9973 | 0.9951 | 0.9918 | 0.9934 | 0.9901 | 0.9944 | 0.9998 | 10 | 62.5182 | 122461 |
| tfidf_char_35 | cnb | 0.9771 | 0.9572 | 0.9281 | 0.9439 | 0.9128 | 0.9512 | 0.9952 | 86 | 60.3111 | 122461 |
| tfidf_word_char | logreg | 0.9963 | 0.9931 | 0.9885 | 0.9885 | 0.9885 | 0.9931 | 0.9997 | 14 | 84.8081 | 222461 |
| tfidf_word_char | linsvc | 0.9973 | 0.9951 | 0.9918 | 0.9918 | 0.9918 | 0.9951 | 0.9999 | 10 | 77.2779 | 222461 |
| tfidf_word_char | cnb | 0.9832 | 0.9693 | 0.9486 | 0.9417 | 0.9556 | 0.9721 | 0.9971 | 63 | 75.4525 | 222461 |
| lsa_300 | logreg | 0.9971 | 0.9946 | 0.9910 | 0.9838 | 0.9984 | 0.9976 | 0.9998 | 11 | 69.5659 | 300 |
| lsa_300 | linsvc | 0.9971 | 0.9946 | 0.9910 | 0.9838 | 0.9984 | 0.9976 | 0.9998 | 11 | 69.2202 | 300 |

## Exp B - preprocessing ablation (validation)

| variant | representation | classifier | accuracy | macro_f1 | f1_fake | precision_fake | recall_fake | balanced_accuracy | roc_auc | n_errors | feat_plus_fit_seconds | n_features |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| leakstrip+minimal (title+text) | tfidf_word_12 | logreg | 0.9952 | 0.9912 | 0.9852 | 0.9820 | 0.9885 | 0.9925 | 0.9996 | 18 | 21.6785 | 100000 |
| leakstrip+full_clean (title+text) | tfidf_word_12 | logreg | 0.9947 | 0.9902 | 0.9836 | 0.9820 | 0.9852 | 0.9908 | 0.9995 | 20 | 16.0349 | 100000 |
| leakstrip+minimal (text only) | tfidf_word_12 | logreg | 0.9944 | 0.9897 | 0.9828 | 0.9804 | 0.9852 | 0.9907 | 0.9995 | 21 | 21.4196 | 100000 |
| leakstrip+minimal (title only) | tfidf_word_12 | logreg | 0.9576 | 0.9245 | 0.8745 | 0.8407 | 0.9112 | 0.9389 | 0.9886 | 159 | 0.8483 | 15183 |
| no artifact normalisation (ID2 off) | tfidf_word_12 | logreg | 0.9952 | 0.9912 | 0.9852 | 0.9820 | 0.9885 | 0.9925 | 0.9996 | 18 | 27.4398 | 100000 |
| leakstrip+minimal (title+text) | tfidf_char_35 | linsvc | 0.9973 | 0.9951 | 0.9918 | 0.9934 | 0.9901 | 0.9944 | 0.9998 | 10 | 54.9136 | 122461 |
| no artifact normalisation (ID2 off) | tfidf_char_35 | linsvc | 0.9984 | 0.9971 | 0.9951 | 0.9934 | 0.9967 | 0.9977 | 0.9999 | 6 | 55.9445 | 128044 |

## Exp C - leakage ablation (diagnostic, validation)

| variant | accuracy | macro_f1 | f1_fake | precision_fake | recall_fake | balanced_accuracy | roc_auc | n_errors | feat_plus_fit_seconds | n_features |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 RAW text (no ftfy/leak strip/punct norm) | 0.9981 | 0.9966 | 0.9943 | 0.9902 | 0.9984 | 0.9982 | 0.9999 | 7 | 23.6734 | 100000 |
| C2 CLEANED text | 0.9952 | 0.9912 | 0.9852 | 0.9820 | 0.9885 | 0.9925 | 0.9996 | 18 | 22.7096 | 100000 |
| C3 subject-only one-hot + logreg | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | nan | 3 |
| C4 binary '(Reuters)' flag only | 0.9920 | 0.9856 | 0.9759 | 0.9530 | 1.0000 | 0.9952 | 0.9952 | 30 | nan | 1 |
| C5 binary missing-space-after-stop flag only (raw text) | 0.9888 | 0.9798 | 0.9663 | 0.9422 | 0.9918 | 0.9900 | 0.9900 | 42 | nan | 1 |

## Exp D - temporal split (diagnostic, not used for selection)

| representation | classifier | train_real | train_fake | test_real | test_fake | accuracy | macro_f1 | balanced_accuracy | n_errors | cutoff |
|---|---|---|---|---|---|---|---|---|---|---|
| tfidf_word_char | linsvc | 8301 | 3097 | 12625 | 959 | 0.9968 | 0.9878 | 0.9944 | 44 | 2017-07-01 |
| tfidf_word_12 | logreg | 8301 | 3097 | 12625 | 959 | 0.9932 | 0.9750 | 0.9906 | 92 | 2017-07-01 |


Selected: tfidf_word_char + linsvc. Total wall-clock: 933.4s
