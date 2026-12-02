#!/usr/bin/env python3
"""
Synthetic data for an under-represented group of credit applicants:
how valid, how realistic, and how useful?

Dataset : South German Credit (UCI #522, corrected version of Statlog German Credit)
          or the original Statlog german.data (use --format statlog).
Group   : applicants under 25 (about 15% of the data).

Generators compared (all fitted on the training fold only):
  1. none           - real data only (baseline)
  2. oversample     - duplicate real young applicants (random oversampling)
  3. smote          - SMOTE on the one-hot-encoded table (the common naive pipeline)
  4. smote_nc       - SMOTE-NC (interpolates numbers, majority-votes categories)
  5. copula         - Gaussian copula fitted per (group, class) cell
  6. rule_aware     - CART-based sequential sampler in a plausible causal order,
                      conditioned on class and group, fitted on all training rows,
                      with rejection of rows that break domain rules
                      (a simple stand-in for the constrained generators the PhD would develop)

Measurements (repeated stratified k-fold cross-validation):
  A. validity      - % of synthetic rows breaking at least one domain rule
  B. novelty       - % of synthetic rows that are exact copies of a real training row
  C. realism       - AUC of a classifier trying to tell synthetic from real young applicants
                     (0.5 = indistinguishable)
  D. augmentation  - train a scorecard (logistic regression) on real + synthetic rows,
                     evaluate on REAL held-out applicants: balanced accuracy, default recall
                     and false-rejection rate for young applicants, plus overall AUC
  E. audit         - use synthetic young applicants as a stress-test set for a model trained
                     on real data; compare the estimated young-group balanced error with the
                     true error on real held-out young applicants (absolute gap, lower = better)

Requires only numpy, pandas, scikit-learn.
Usage:
  python benchmark.py --data SouthGermanCredit.asc --format sgc --out results_sgc
  python benchmark.py --data german.data --format statlog --out results_statlog
"""
import os
# single-threaded maths libraries: this workload is many small fits, and multi-threading
# makes it dramatically slower on small machines
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from scipy.stats import norm

# --------------------------------------------------------------------------------------
# Schema (English names from the South German Credit code table; same column order in
# the Statlog file)
# --------------------------------------------------------------------------------------
COLS = ["status", "duration", "credit_history", "purpose", "amount", "savings",
        "employment_duration", "installment_rate", "personal_status_sex", "other_debtors",
        "present_residence", "property", "age", "other_installment_plans", "housing",
        "number_credits", "job", "people_liable", "telephone", "foreign_worker", "credit_risk"]
NUMERIC = ["duration", "amount", "age"]
CATEGORICAL = [c for c in COLS[:-1] if c not in NUMERIC]
# valid codes per the code table (purpose 7 = education is valid even though unobserved)
VALID = {
    "status": [1, 2, 3, 4], "credit_history": [0, 1, 2, 3, 4], "purpose": list(range(11)),
    "savings": [1, 2, 3, 4, 5], "employment_duration": [1, 2, 3, 4, 5],
    "installment_rate": [1, 2, 3, 4], "personal_status_sex": [1, 2, 3, 4],
    "other_debtors": [1, 2, 3], "present_residence": [1, 2, 3, 4], "property": [1, 2, 3, 4],
    "other_installment_plans": [1, 2, 3], "housing": [1, 2, 3], "number_credits": [1, 2, 3, 4],
    "job": [1, 2, 3, 4], "people_liable": [1, 2], "telephone": [1, 2], "foreign_worker": [1, 2],
}
# minimum years implied by each employment-duration code (unemployed, <1, 1-4, 4-7, >=7)
EMP_MIN_YEARS = {1: 0, 2: 0, 3: 1, 4: 4, 5: 7}
# plausible causal order for the sequential sampler: who the person is, then their
# work and home situation, then their finances, then the loan they ask for
CAUSAL_ORDER = ["age", "personal_status_sex", "people_liable", "foreign_worker", "job",
                "employment_duration", "present_residence", "housing", "property", "telephone",
                "savings", "status", "credit_history", "number_credits",
                "other_installment_plans", "other_debtors", "purpose", "amount", "duration",
                "installment_rate"]
YOUNG_AGE = 25


def load(path, fmt):
    if fmt == "sgc":
        d = pd.read_csv(path, sep=r"\s+")
        d.columns = COLS
        y = (d["credit_risk"] == 0).astype(int)  # 1 = bad credit (default)
    else:  # statlog: symbolic codes like A11, A410; class 1 = good, 2 = bad
        d = pd.read_csv(path, sep=r"\s+", header=None)
        d.columns = COLS
        for i, c in enumerate(COLS[:-1], start=1):
            if c in CATEGORICAL:
                d[c] = d[c].astype(str).str.replace(f"A{i}", "", n=1, regex=False).astype(int)
        # after stripping the attribute prefix (A1, A2, ...) the level numbers fall in the same
        # ranges as VALID. Level MEANINGS differ for some attributes (e.g. status), which does
        # not matter for one-hot models; employment_duration has the same order in both files.
        y = (d["credit_risk"] == 2).astype(int)
    X = d[COLS[:-1]].copy()
    return X, y.values


# --------------------------------------------------------------------------------------
# Domain rules
# --------------------------------------------------------------------------------------
def calibrate_min_start_age(X):
    """Earliest working-start age implied by the real data, so every real applicant passes."""
    start = X["age"] - X["employment_duration"].map(EMP_MIN_YEARS)
    return int(start.min())


def rule_violations(S, min_start_age):
    """S: DataFrame in raw space (may contain non-integer or invalid values).
    Returns a boolean DataFrame, one column per rule."""
    v = pd.DataFrame(index=S.index)
    bad_cat = np.zeros(len(S), dtype=bool)
    for c in CATEGORICAL:
        x = S[c].values.astype(float)
        bad_cat |= ~np.isin(x, VALID[c])
    v["invalid_category"] = bad_cat
    v["out_of_range"] = ((S["duration"] < 1) | (S["amount"] <= 0) |
                         (S["age"] < 18) | (S["age"] > 100)).values
    emp = S["employment_duration"].round().clip(1, 5).astype(int).map(EMP_MIN_YEARS)
    v["employment_longer_than_working_life"] = ((S["age"] - emp) < min_start_age).values
    # data-type issue only (fixable by rounding); reported separately, not in the headline
    v["non_integer_number"] = np.zeros(len(S), dtype=bool)
    for c in NUMERIC:
        v["non_integer_number"] |= (np.abs(S[c].values - np.round(S[c].values)) > 1e-9)
    return v


# --------------------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------------------
class Encoder:
    """One-hot for categorical codes, standardised log/plain numerics."""

    def fit(self, X):
        self.mu = {c: X[c].mean() for c in NUMERIC}
        self.sd = {c: X[c].std() for c in NUMERIC}
        self.cols = []
        for c in CATEGORICAL:
            self.cols += [(c, k) for k in VALID[c]]
        return self

    def transform(self, X):
        out = [((X[c].values - self.mu[c]) / self.sd[c])[:, None] for c in NUMERIC]
        for c in CATEGORICAL:
            out.append(np.stack([(X[c].values == k).astype(float) for k in VALID[c]], axis=1))
        return np.hstack(out)

    def inverse_numeric(self, Z):
        """Decode an encoded matrix back to raw numbers; categorical blocks that are not an
        exact one-hot vector are decoded as NaN (invalid)."""
        S = pd.DataFrame()
        for i, c in enumerate(NUMERIC):
            S[c] = Z[:, i] * self.sd[c] + self.mu[c]
        j = len(NUMERIC)
        for c in CATEGORICAL:
            k = len(VALID[c])
            block = Z[:, j:j + k]
            exact = np.all(np.isclose(block, 0) | np.isclose(block, 1), axis=1) & np.isclose(block.sum(1), 1)
            vals = np.array(VALID[c])[block.argmax(1)].astype(float)
            vals[~exact] = np.nan
            S[c] = vals
            j += k
        return S[COLS[:-1]]


# --------------------------------------------------------------------------------------
# Generators. Each returns (raw DataFrame or None, encoded matrix, labels) for n_per_cell
# rows per (young, class) cell, using only the training fold.
# --------------------------------------------------------------------------------------
def gen_oversample(Xtr, ytr, young, targets, rng, enc, **_):
    rows, labs = [], []
    for lab, n in targets.items():
        pool = Xtr[(young) & (ytr == lab)]
        idx = rng.integers(0, len(pool), n)
        rows.append(pool.iloc[idx]); labs.append(np.full(n, lab))
    S = pd.concat(rows, ignore_index=True)
    return S, enc.transform(S), np.concatenate(labs)


def _smote_points(Z, n, rng, k=5):
    k = min(k, len(Z) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Z)
    _, idx = nn.kneighbors(Z)
    base = rng.integers(0, len(Z), n)
    neigh = idx[base, rng.integers(1, k + 1, n)]
    gap = rng.random((n, 1))
    return base, neigh, gap


def gen_smote(Xtr, ytr, young, targets, rng, enc, **_):
    Zs, labs = [], []
    for lab, n in targets.items():
        Z = enc.transform(Xtr[(young) & (ytr == lab)])
        b, nb, g = _smote_points(Z, n, rng)
        Zs.append(Z[b] + g * (Z[nb] - Z[b])); labs.append(np.full(n, lab))
    Z = np.vstack(Zs)
    return enc.inverse_numeric(Z), Z, np.concatenate(labs)


def gen_smote_nc(Xtr, ytr, young, targets, rng, enc, **_):
    rows, labs = [], []
    for lab, n in targets.items():
        P = Xtr[(young) & (ytr == lab)].reset_index(drop=True)
        # neighbour search on standardised numerics + one-hot categoricals (SMOTE-NC uses the
        # median numeric std as the categorical mismatch penalty; one-hot with scaling is close)
        Z = enc.transform(P)
        k = min(5, len(P) - 1)
        _, idx = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
        base = rng.integers(0, len(P), n)
        neigh = idx[base, rng.integers(1, k + 1, n)]
        gap = rng.random(n)
        S = pd.DataFrame(index=range(n), columns=COLS[:-1], dtype=float)
        for c in NUMERIC:
            S[c] = P[c].values[base] + gap * (P[c].values[neigh] - P[c].values[base])
        for c in CATEGORICAL:
            # majority vote among the base point's k nearest neighbours
            votes = P[c].values[idx[base, 1:]]
            S[c] = [pd.Series(r).mode().iloc[0] for r in votes]
        rows.append(S); labs.append(np.full(n, lab))
    S = pd.concat(rows, ignore_index=True)
    return S, enc.transform(S), np.concatenate(labs)


def gen_copula(Xtr, ytr, young, targets, rng, enc, **_):
    rows, labs = [], []
    for lab, n in targets.items():
        P = Xtr[(young) & (ytr == lab)].reset_index(drop=True)
        m = len(P)
        # normal scores from ranks with random tie-breaking (discrete columns)
        U = np.column_stack([(pd.Series(P[c].values + rng.random(m) * 1e-6).rank().values - 0.5) / m
                             for c in P.columns])
        Gz = norm.ppf(U)
        cov = LedoitWolf().fit(Gz).covariance_
        sd = np.sqrt(np.diag(cov)); corr = cov / np.outer(sd, sd)
        draw = rng.multivariate_normal(np.zeros(len(P.columns)), corr, size=n)
        Us = norm.cdf(draw)
        S = pd.DataFrame({c: np.quantile(P[c].values, Us[:, i], method="inverted_cdf")
                          for i, c in enumerate(P.columns)})
        rows.append(S); labs.append(np.full(n, lab))
    S = pd.concat(rows, ignore_index=True)
    return S, enc.transform(S), np.concatenate(labs)


def gen_rule_aware(Xtr, ytr, young, targets, rng, enc, min_start_age, max_tries=50, **_):
    """CART-based sequential synthesiser (in the spirit of synthpop's CART method):
    features are sampled one at a time in CAUSAL_ORDER, each from the leaf of a tree fitted on
    ALL training rows with inputs (class, young, previously sampled features). Borrowing
    structure from the majority is what lets it work with ~50 rows per cell. Rows breaking a
    domain rule are rejected and resampled."""
    D = Xtr.copy()
    D["_y"] = ytr
    D["_young"] = young.astype(int)
    models = {}
    for i, c in enumerate(CAUSAL_ORDER[1:], start=1):
        inputs = ["_y", "_young"] + CAUSAL_ORDER[:i]
        Tree = DecisionTreeRegressor if c in NUMERIC else DecisionTreeClassifier
        t = Tree(min_samples_leaf=8, random_state=int(rng.integers(1e9))).fit(D[inputs], D[c])
        leaves = t.apply(D[inputs])
        leaf_vals = {lf: D[c].values[leaves == lf] for lf in np.unique(leaves)}
        models[c] = (t, inputs, leaf_vals)

    def sample(lab, n):
        S = pd.DataFrame({"_y": np.full(n, lab), "_young": np.ones(n, dtype=int)})
        ages = Xtr.loc[(young) & (ytr == lab), "age"].values
        S["age"] = rng.choice(ages, n)
        for c in CAUSAL_ORDER[1:]:
            t, inputs, leaf_vals = models[c]
            lf = t.apply(S[inputs])
            S[c] = [rng.choice(leaf_vals[l]) for l in lf]  # sample a real value from the leaf
        return S[COLS[:-1]]

    rows, labs = [], []
    for lab, n in targets.items():
        keep = []
        need = n
        for _ in range(max_tries):
            S = sample(lab, max(need * 2, 10))
            ok = ~rule_violations(S, min_start_age)[["invalid_category", "out_of_range",
                                                    "employment_longer_than_working_life"]].any(axis=1)
            keep.append(S[ok.values])
            need = n - sum(len(k) for k in keep)
            if need <= 0:
                break
        S = pd.concat(keep, ignore_index=True).iloc[:n]
        rows.append(S); labs.append(np.full(len(S), lab))
    S = pd.concat(rows, ignore_index=True)
    return S, enc.transform(S), np.concatenate(labs)


GENERATORS = {
    "oversample": gen_oversample,
    "smote": gen_smote,
    "smote_nc": gen_smote_nc,
    "copula": gen_copula,
    "rule_aware": gen_rule_aware,
}


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
MODEL = "lr"


def scorecard():
    if MODEL == "hgb":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
    return LogisticRegression(max_iter=2000, C=1.0)


def group_metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    out = {"bal_acc": balanced_accuracy_score(y, pred) if len(np.unique(y)) > 1 else np.nan}
    out["default_recall"] = pred[y == 1].mean() if (y == 1).any() else np.nan
    out["false_rejection"] = pred[y == 0].mean() if (y == 0).any() else np.nan
    return out


def realism_auc(Zreal_tr, Zsyn_tr, Zreal_te, Zsyn_te, seed):
    """Train a discriminator on training-fold real vs synthetic rows, then score it on
    HELD-OUT real rows vs fresh synthetic rows. Using held-out real rows stops generators that
    copy (or nearly copy) training rows from looking 'more real than real'."""
    clf = HistGradientBoostingClassifier(max_iter=100, random_state=seed)
    clf.fit(np.vstack([Zreal_tr, Zsyn_tr]), np.r_[np.zeros(len(Zreal_tr)), np.ones(len(Zsyn_tr))])
    X = np.vstack([Zreal_te, Zsyn_te])
    t = np.r_[np.zeros(len(Zreal_te)), np.ones(len(Zsyn_te))]
    return roc_auc_score(t, clf.predict_proba(X)[:, 1])


def is_copy(Sraw, Xpool):
    if Sraw.isna().any(axis=None):
        Sraw = Sraw.fillna(-999)
    keys = set(map(tuple, Xpool.values.astype(float)))
    return np.array([tuple(r) in keys for r in Sraw.values.astype(float)])


# --------------------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------------------
def run(args):
    global MODEL
    MODEL = args.model
    X, y = load(args.data, args.format)
    young_all = (X["age"] < YOUNG_AGE).values
    min_start = calibrate_min_start_age(X)
    real_viol = rule_violations(X, min_start)
    info = {
        "n": len(X), "default_rate": float(y.mean()), "n_young": int(young_all.sum()),
        "young_default_rate": float(y[young_all].mean()),
        "older_default_rate": float(y[~young_all].mean()),
        "min_start_age_calibrated": min_start,
        "real_rows_breaking_rules_pct": float(100 * real_viol.drop(columns="non_integer_number").any(axis=1).mean()),
    }
    print(json.dumps(info, indent=2))

    strata = y * 2 + young_all  # stratify on class x group
    rows = []
    t0 = time.time()
    for rep in range(args.repeats):
        skf = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed + rep)
        for fold, (tr, te) in enumerate(skf.split(X, strata)):
            split_seed = args.seed + 1000 * rep + fold
            Xtr, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
            ytr, yte = y[tr], y[te]
            ytr_young, yte_young = young_all[tr], young_all[te]
            enc = Encoder().fit(Xtr)
            Ztr, Zte = enc.transform(Xtr), enc.transform(Xte)

            # augmentation target: double the young group and balance its classes
            n_young = int(ytr_young.sum())
            targets_aug = {}
            for lab in (0, 1):
                have = int(((ytr_young) & (ytr == lab)).sum())
                targets_aug[lab] = max(n_young - have, 0)
            # audit / quality sample: a fixed-size synthetic young set per class
            targets_audit = {0: args.audit_n, 1: args.audit_n}

            # baseline model on real data (also the model being audited)
            base = scorecard().fit(Ztr, ytr)
            p_base = base.predict_proba(Zte)[:, 1]
            true_young = group_metrics(yte[yte_young], p_base[yte_young])
            true_err = 1 - true_young["bal_acc"]

            rec = {"rep": rep, "fold": fold, "method": "none",
                   "overall_auc": roc_auc_score(yte, p_base)}
            rec.update({f"young_{k}": v for k, v in true_young.items()})
            rec.update({f"older_{k}": v for k, v in group_metrics(yte[~yte_young], p_base[~yte_young]).items()})
            rows.append(rec)

            for name, gen in GENERATORS.items():
                rng = np.random.default_rng(split_seed)
                # --- quality + audit sample
                Sraw, Zs, ls = gen(Xtr, ytr, ytr_young, targets_audit, rng, enc, min_start_age=min_start)
                viol = rule_violations(Sraw.fillna(-1), min_start)
                # rows whose categories could not be decoded are invalid by definition
                viol["invalid_category"] |= Sraw[CATEGORICAL].isna().any(axis=1).values
                headline = viol[["invalid_category", "out_of_range",
                                 "employment_longer_than_working_life"]].any(axis=1)
                perm = rng.permutation(len(Zs))
                n_r = int(ytr_young.sum())
                rec = {"rep": rep, "fold": fold, "method": name,
                       "pct_rows_breaking_rules": 100 * headline.mean(),
                       "pct_invalid_category": 100 * viol["invalid_category"].mean(),
                       "pct_employment_rule": 100 * viol["employment_longer_than_working_life"].mean(),
                       "pct_non_integer_number": 100 * viol["non_integer_number"].mean(),
                       "pct_exact_copies": 100 * is_copy(Sraw, Xtr).mean(),
                       "realism_auc": realism_auc(Ztr[ytr_young], Zs[perm[:n_r]], Zte[yte_young],
                                                  Zs[perm[n_r:n_r + int(yte_young.sum())]], split_seed)}
                # audit: estimate the baseline model's young-group balanced error on synthetic rows
                est = group_metrics(ls, base.predict_proba(Zs)[:, 1])
                rec["audit_est_error"] = 1 - est["bal_acc"]
                rec["audit_true_error"] = true_err
                rec["audit_abs_gap"] = abs(rec["audit_est_error"] - true_err)

                # --- augmentation
                rng = np.random.default_rng(split_seed + 7)
                _, Za, la = gen(Xtr, ytr, ytr_young, targets_aug, rng, enc, min_start_age=min_start)
                m = scorecard().fit(np.vstack([Ztr, Za]), np.r_[ytr, la])
                p = m.predict_proba(Zte)[:, 1]
                rec["overall_auc"] = roc_auc_score(yte, p)
                rec.update({f"young_{k}": v for k, v in group_metrics(yte[yte_young], p[yte_young]).items()})
                rec.update({f"older_{k}": v for k, v in group_metrics(yte[~yte_young], p[~yte_young]).items()})
                rows.append(rec)
        print(f"repeat {rep + 1}/{args.repeats} done ({time.time() - t0:.0f}s)", flush=True)

    R = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    R.to_csv(os.path.join(args.out, "per_split.csv"), index=False)

    order = ["none"] + list(GENERATORS)
    metrics = ["pct_rows_breaking_rules", "pct_invalid_category", "pct_employment_rule",
               "pct_non_integer_number", "pct_exact_copies", "realism_auc",
               "audit_est_error", "audit_true_error", "audit_abs_gap",
               "overall_auc", "young_bal_acc", "young_default_recall", "young_false_rejection",
               "older_bal_acc"]
    mean = R.groupby("method")[metrics].mean().reindex(order)
    std = R.groupby("method")[metrics].std().reindex(order)
    # paired comparison with the real-data-only baseline, per split
    base = R[R.method == "none"].set_index(["rep", "fold"])
    wins = {}
    for name in GENERATORS:
        r = R[R.method == name].set_index(["rep", "fold"])
        d = r["young_bal_acc"] - base["young_bal_acc"]
        wins[name] = {"young_bal_acc_diff_mean": d.mean(), "young_bal_acc_diff_sd": d.std(),
                      "pct_splits_better": 100 * (d > 0).mean(),
                      "pct_splits_worse": 100 * (d < 0).mean()}
    W = pd.DataFrame(wins).T
    summary = pd.concat({"mean": mean, "sd": std}, axis=1)
    summary.to_csv(os.path.join(args.out, "summary.csv"))
    W.to_csv(os.path.join(args.out, "vs_baseline.csv"))
    with open(os.path.join(args.out, "data_info.json"), "w") as f:
        json.dump(info | {"model": args.model, "repeats": args.repeats, "folds": args.folds, "seed": args.seed,
                          "audit_n_per_class": args.audit_n}, f, indent=2)
    pd.set_option("display.width", 200)
    print(mean.round(3).T)
    print(W.round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--format", choices=["sgc", "statlog"], default="sgc")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--audit_n", type=int, default=200, help="synthetic rows per class for quality/audit")
    ap.add_argument("--model", choices=["lr", "hgb"], default="lr",
                    help="lr = logistic-regression scorecard (default), hgb = gradient boosting")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    run(ap.parse_args())
