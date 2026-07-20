"""Validation harness for the TabPFN football pipeline.

Backtests the competition metric (average multi-class log-loss) with leakage-safe,
walk-forward and tournament-holdout splits, and compares TabPFN against reference
baselines (uniform, base-rate, Elo-only). The headline fold is the 2026 World Cup
group stage already in the data: the same teams and neutral venues we are predicting.

Every fold trains only on matches before the test window, so the measured log-loss is
an honest estimate of the leaderboard score. Features are built once (a single
chronological pass with no future leakage) and sliced by date per fold.

Usage:
    uv run python validate.py                                  # wc2026 + past World Cups
    uv run python validate.py --folds wc2026,worldcups,majors,months --months 6
"""
import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from tabpfn import TabPFNClassifier

from predict import load_data, build_features, FEATURES, MAX_TRAIN

CACHE = ".feats_cache.pkl"
LABELS = ["home_win", "draw", "away_win"]   # canonical order, matches submission columns


# ----------------------------------------------------------------------- metrics
def _onehot(y):
    Y = np.zeros((len(y), 3))
    for i, v in enumerate(y):
        Y[i, LABELS.index(v)] = 1.0
    return Y


def to_canonical(proba, classes):
    """Reorder a proba matrix whose columns follow `classes` into LABELS order."""
    idx = [list(classes).index(lbl) for lbl in LABELS]
    return np.asarray(proba, float)[:, idx]


def log_loss(y, proba, eps=1e-15):
    """Average multi-class log-loss: the competition's leaderboard metric."""
    P = np.clip(np.asarray(proba, float), eps, 1 - eps)
    P = P / P.sum(1, keepdims=True)
    yi = np.array([LABELS.index(v) for v in y])
    return float(-np.log(P[np.arange(len(y)), yi]).mean())


def brier(y, proba):
    return float(((np.asarray(proba, float) - _onehot(y)) ** 2).sum(1).mean())


def accuracy(y, proba):
    pred = np.array(LABELS)[np.asarray(proba, float).argmax(1)]
    return float((pred == np.asarray(y)).mean())


def ece(y, proba, n_bins=10):
    """Expected calibration error on the top predicted class."""
    proba = np.asarray(proba, float)
    conf, pred = proba.max(1), np.array(LABELS)[proba.argmax(1)]
    hit = (pred == np.asarray(y)).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(e)


def bootstrap_ci(y, proba, n=2000, seed=0):
    """95% percentile bootstrap interval for the pooled log-loss."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    N = len(y)
    s = [log_loss(y[idx], proba[idx]) for idx in (rng.integers(0, N, N) for _ in range(n))]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


# --------------------------------------------------------------------- baselines
def b_uniform(n):
    return np.full((n, 3), 1 / 3)


def b_base_rate(y_train, n):
    p = np.array([(np.asarray(y_train) == lbl).mean() for lbl in LABELS])
    return np.tile(p / p.sum(), (n, 1))


def b_elo(train, test, feats=("elo_diff",)):
    """Multinomial logistic regression on the Elo difference only."""
    clf = LogisticRegression(max_iter=2000)
    clf.fit(train[list(feats)].values, train["outcome"].values)
    return to_canonical(clf.predict_proba(test[list(feats)].values), clf.classes_)


# ------------------------------------------------------------------------ tabpfn
def fit_tabpfn(pool, features=FEATURES, **kw):
    params = dict(ignore_pretraining_limits=True, device="auto", random_state=42)
    params.update(kw)
    clf = TabPFNClassifier(**params)
    clf.fit(pool[list(features)].values, pool["outcome"].values)
    return clf


# ------------------------------------------------------------------------- folds
PAST_WORLD_CUPS = [("FIFA World Cup", y) for y in (2014, 2018, 2022)]
MAJORS = [("UEFA Euro", 2021), ("UEFA Euro", 2024),
          ("Copa América", 2021), ("Copa América", 2024)]


def tournament_fold(played, name, year):
    test = played[(played["tournament"] == name) & (played["date"].dt.year == year)]
    if not len(test):
        return None
    return f"{name} {year}", played[played["date"] < test["date"].min()], test


def month_folds(played, k):
    last = played["date"].max().to_period("M")
    out = []
    for i in range(1, k + 1):
        m = last - i
        test = played[(played["date"] >= m.start_time) & (played["date"] < (m + 1).start_time)]
        if len(test) >= 10:
            out.append((str(m), played[played["date"] < m.start_time], test))
    return out[::-1]


def make_folds(played, groups, months):
    folds = []
    if "wc2026" in groups:
        folds.append(tournament_fold(played, "FIFA World Cup", 2026))
    if "worldcups" in groups:
        folds += [tournament_fold(played, n, y) for n, y in PAST_WORLD_CUPS]
    if "majors" in groups:
        folds += [tournament_fold(played, n, y) for n, y in MAJORS]
    folds = [f for f in folds if f is not None]
    if "months" in groups:
        folds += month_folds(played, months)
    return folds


# ---------------------------------------------------------------------- backtest
METHODS = ["tabpfn", "elo", "base_rate", "uniform"]


def run_fold(train, test, max_train, tabpfn_kw, features=FEATURES):
    pool = train.tail(max_train)
    clf = fit_tabpfn(pool, features=features, **tabpfn_kw)
    return test["outcome"].values, {
        "tabpfn":    to_canonical(clf.predict_proba(test[list(features)].values), clf.classes_),
        "elo":       b_elo(pool, test),
        "base_rate": b_base_rate(pool["outcome"].values, len(test)),
        "uniform":   b_uniform(len(test)),
    }


def load_feats(refresh=False):
    if os.path.exists(CACHE) and not refresh:
        with open(CACHE, "rb") as fh:
            return pickle.load(fh)
    feats = build_features(load_data())
    with open(CACHE, "wb") as fh:
        pickle.dump(feats, fh)
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="wc2026,worldcups",
                    help="comma list of: wc2026, worldcups, majors, months")
    ap.add_argument("--months", type=int, default=6)
    ap.add_argument("--max-train", type=int, default=MAX_TRAIN)
    ap.add_argument("--n-estimators", type=int, default=8)
    ap.add_argument("--refresh", action="store_true", help="rebuild the feature cache")
    ap.add_argument("--out", default="validation_oof.csv")
    args = ap.parse_args()

    played = load_feats(args.refresh)
    played = played[played["outcome"].notna()].copy()
    folds = make_folds(played, set(args.folds.split(",")), args.months)
    print(f"{len(folds)} folds: " + ", ".join(n for n, _, _ in folds))

    tkw = dict(n_estimators=args.n_estimators)
    per_fold, pooled, pooled_y, oof = [], {m: [] for m in METHODS}, [], []
    for name, train, test in folds:
        t0 = time.time()
        y, preds = run_fold(train, test, args.max_train, tkw)
        row = {"fold": name, "n": len(y), **{m: log_loss(y, preds[m]) for m in METHODS}}
        row["tab_acc"], row["tab_ece"] = accuracy(y, preds["tabpfn"]), ece(y, preds["tabpfn"])
        per_fold.append(row)
        pooled_y.extend(y)
        for m in METHODS:
            pooled[m].append(preds[m])
        tp = preds["tabpfn"]
        oof += [{"fold": name, "outcome": y[i], "p_home_win": tp[i, 0],
                 "p_draw": tp[i, 1], "p_away_win": tp[i, 2]} for i in range(len(y))]
        print(f"  {name:<22} n={len(y):>3}  tabpfn={row['tabpfn']:.3f}  "
              f"elo={row['elo']:.3f}  base={row['base_rate']:.3f}  ({time.time() - t0:.0f}s)")

    Y = np.array(pooled_y)
    P = {m: np.vstack(pooled[m]) for m in METHODS}

    print("\n=== per-fold log-loss ===")
    print(pd.DataFrame(per_fold).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== pooled across folds (micro-average = the competition metric) ===")
    for m in METHODS:
        print(f"  {m:<10} {log_loss(Y, P[m]):.4f}")
    lo, hi = bootstrap_ci(Y, P["tabpfn"])
    print(f"\n  tabpfn 95% CI [{lo:.3f}, {hi:.3f}]  brier {brier(Y, P['tabpfn']):.3f}  "
          f"acc {accuracy(Y, P['tabpfn']):.3f}  ece {ece(Y, P['tabpfn']):.3f}")

    pd.DataFrame(oof).to_csv(args.out, index=False)
    print(f"\nout-of-fold TabPFN predictions -> {args.out} (input to the calibration step)")


if __name__ == "__main__":
    main()
