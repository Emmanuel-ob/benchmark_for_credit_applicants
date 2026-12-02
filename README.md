# Synthetic data for under-represented credit applicants: a small benchmark

This is the code behind the "A first test" paragraph in Section 4 Q1 of the Tübingen Innovation PhD application.

**Question.** Applicants under 25 make up 15% of the South German Credit data and
default more often (41% vs 28% for older applicants). If we
generate synthetic young applicants, are the rows valid, are they realistic, do they help a credit model, and do they
give a trustworthy audit of how the model treats young applicants?

## How to run

Requires Python 3.9+ with `numpy`, `pandas`, `scipy` and `scikit-learn` (no deep-learning libraries).

```bash
# corrected data (recommended): SouthGermanCredit.asc from https://archive.ics.uci.edu/dataset/522
python benchmark.py --data SouthGermanCredit.asc --format sgc --out results_sgc_lr

# original Statlog file: german.data from https://archive.ics.uci.edu/dataset/144
python benchmark.py --data german.data --format statlog --out results_statlog_lr

# same experiment with a gradient-boosted model instead of the logistic scorecard
python benchmark.py --data SouthGermanCredit.asc --format sgc --model hgb --out results_sgc_hgb
```

Each run takes about 1–2 minutes (10 repeats × 5-fold stratified cross-validation = 50 splits, seed 0).
Outputs: `summary.csv` (mean and SD per method), `per_split.csv` (every split), `vs_baseline.csv` (paired
comparison with real-data-only training) and `data_info.json`. The results folders in this zip are from the runs
quoted in the application.

## What is compared

| Generator | What it does |
|---|---|
| Random oversampling | Duplicates real young applicants. |
| SMOTE (one-hot table) | Interpolates between neighbours after one-hot encoding, the common naive pipeline. |
| SMOTE-NC | Interpolates numbers; takes categories by majority vote of neighbours. |
| Gaussian copula | Fits each (age group × outcome) cell with a copula over empirical marginals. |
| Rule-aware sequential (CART) | Samples one feature at a time in a plausible causal order (age → personal situation → job and employment → housing → finances → loan). Each feature comes from a decision-tree leaf fitted on **all** training rows, conditioned on outcome and age group. Rows breaking a domain rule are rejected. Similar in spirit to the CART method in the R package synthpop. |

All generators see only the training fold.

## Measurements

- **% rows breaking rules**: an invalid category value, an out-of-range number, or employment longer than the
  applicant's working life (age minus minimum employment years below 13, a threshold
  calibrated so all 1,000 real applicants pass). Non-integer ages and amounts are counted separately
  (`pct_non_integer_number`), because rounding fixes them.
- **% exact copies**: synthetic rows identical to a real training applicant (a privacy concern).
- **Realism AUC**: a gradient-boosted discriminator is trained on training-fold real vs synthetic young applicants,
  then scored on *held-out* real young applicants vs fresh synthetic rows. 0.5 means indistinguishable.
- **Augmentation**: the young group in training is doubled and class-balanced with synthetic rows. The model is
  evaluated on real held-out applicants (young balanced accuracy, default recall, false rejection of good applicants).
- **Audit gap**: a model trained on real data only is "audited" with 200 synthetic young applicants per class. The
  audit gap is |estimated − true| young-group balanced error, where the truth comes from real held-out young applicants.

## Results: South German Credit, logistic-regression scorecard (50 splits, means)

| Method | % rows breaking rules | % exact copies | Realism AUC (0.5 best) | Audit gap (lower better) | Young bal. acc. | Young default recall | Young false rejection | Overall AUC |
|---|---|---|---|---|---|---|---|---|
| Real data only | – | – | – | – | 0.632 | 0.516 | 0.252 | 0.779 |
| Random oversampling | 0.0 | 100.0 | 0.515 | 0.092 | 0.634 | 0.573 | 0.305 | 0.775 |
| SMOTE (one-hot table) | 99.8 | 0.0 | 0.993 | 0.098 | 0.628 | 0.572 | 0.315 | 0.775 |
| SMOTE-NC | 0.0 | 0.0 | 0.933 | 0.160 | 0.633 | 0.531 | 0.265 | 0.775 |
| Gaussian copula | 0.1 | 0.0 | 0.662 | 0.097 | 0.640 | 0.581 | 0.302 | 0.777 |
| Rule-aware sequential (CART) | 0.0 | 0.0 | 0.527 | 0.077 | 0.632 | 0.579 | 0.316 | 0.773 |

## Robustness: original Statlog file, same scorecard

| Method | % rows breaking rules | % exact copies | Realism AUC (0.5 best) | Audit gap (lower better) | Young bal. acc. | Young default recall | Young false rejection | Overall AUC |
|---|---|---|---|---|---|---|---|---|
| Real data only | – | – | – | – | 0.629 | 0.522 | 0.265 | 0.786 |
| Random oversampling | 0.0 | 100.0 | 0.528 | 0.079 | 0.630 | 0.587 | 0.327 | 0.781 |
| SMOTE (one-hot table) | 99.8 | 0.0 | 0.994 | 0.103 | 0.631 | 0.585 | 0.323 | 0.781 |
| SMOTE-NC | 0.0 | 0.0 | 0.948 | 0.162 | 0.634 | 0.547 | 0.279 | 0.782 |
| Gaussian copula | 0.1 | 0.0 | 0.675 | 0.089 | 0.637 | 0.579 | 0.305 | 0.783 |
| Rule-aware sequential (CART) | 0.0 | 0.0 | 0.535 | 0.076 | 0.635 | 0.588 | 0.317 | 0.781 |

## Robustness: gradient-boosted model, South German Credit

| Method | % rows breaking rules | % exact copies | Realism AUC (0.5 best) | Audit gap (lower better) | Young bal. acc. | Young default recall | Young false rejection | Overall AUC |
|---|---|---|---|---|---|---|---|---|
| Real data only | – | – | – | – | 0.653 | 0.533 | 0.228 | 0.768 |
| Random oversampling | 0.0 | 100.0 | 0.515 | 0.347 | 0.648 | 0.545 | 0.248 | 0.766 |
| SMOTE (one-hot table) | 99.8 | 0.0 | 0.993 | 0.297 | 0.639 | 0.545 | 0.267 | 0.765 |
| SMOTE-NC | 0.0 | 0.0 | 0.933 | 0.226 | 0.631 | 0.513 | 0.251 | 0.762 |
| Gaussian copula | 0.1 | 0.0 | 0.662 | 0.090 | 0.627 | 0.563 | 0.308 | 0.768 |
| Rule-aware sequential (CART) | 0.0 | 0.0 | 0.527 | 0.068 | 0.616 | 0.561 | 0.328 | 0.766 |

The first three numeric columns do not depend on the downstream model, so they repeat across tables.

## What the numbers say

1. **Naive SMOTE produces invalid rows.** Run on the one-hot table, about 99.8% of its rows contain fractional
   category values. SMOTE-NC, the copula and the rule-aware generator avoid this (the rule-aware generator by
   construction).
2. **Realism varies a lot.** A discriminator separates SMOTE-NC rows from real applicants almost perfectly
   (AUC ≈ 0.93), copula rows partly (≈ 0.66) and rule-aware rows barely (≈ 0.53). That is close to plain duplication
   (≈ 0.52), but with essentially no copied applicants.
3. **Augmentation does not help.** With the scorecard, no generator changes young-applicant balanced accuracy by
   more than about one point (split-to-split SD ≈ 5 points). The generators trade missed defaults for more rejected
   good applicants. With gradient boosting, every generator makes young-group balanced accuracy slightly *worse*. This
   is in line with Cruz & Hardt (ICLR 2024): many fairness interventions mostly move along the same trade-off.
4. **Audits are where generators differ.** A gradient-boosted model has memorised much of its training data, and
   duplicated and SMOTE rows sit close to that data. So the model looks almost error-free on them, and the audit
   understates its real young-group error by about 30–35 points. The copula (≈ 9 points) and the rule-aware generator
   (≈ 7) are far closer. With the logistic scorecard the gaps are smaller and closer together (rule-aware ≈ 8 vs 9–16
   for the others; rule-aware beats the copula in about 64% of splits).

## Limitations (say these out loud at interview)

- 1,000 applicants, one country, data from the 1970s. There are about 30 young applicants per test fold, so
  per-split numbers are noisy.
- One age threshold (25); no intersectional groups; one cross-feature domain rule, calibrated on the data itself.
- The rule-aware generator is a simple proxy (synthpop-style CART), not a new method. Part of its advantage may come
  from borrowing structure from all applicants rather than only the young cell.
- No deep tabular generators (CTGAN, TVAE, TabDDPM) were run, because they need PyTorch. They are the obvious next
  baseline.
- Even the best audit still underestimates the true error (estimated ≈ 0.32 vs true ≈ 0.35 with gradient boosting).

## Data

South German Credit (Grömping, 2019), UCI Machine Learning Repository dataset 522: a corrected version of Statlog
(German Credit Data), UCI dataset 144 (Hofmann, 1994). The data files are not included; download them from UCI.
