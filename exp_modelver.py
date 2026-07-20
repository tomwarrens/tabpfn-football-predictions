"""Sweep TabPFN model versions (v2.5 / v2.6 / v3) on the knockout harness with the production
config: per_team context + base FEATURES + recent-h2h (k=5). Answers two questions in one run:
is an older/smaller checkpoint better than the current v3 default, and do the versions disagree
enough for a 3-way ensemble to help?

Reports per-version recency-weighted log-loss (comparable to the shipped 0.9492), the mean-pool
ensemble, paired deltas vs v3, and the pairwise prediction disagreement.

    uv run python exp_modelver.py
"""
import numpy as np
import pandas as pd

from context import per_team
from features_h2h import RECENT_H2H_FEATURES, add_recent_h2h
from predict import FEATURES, MAX_TRAIN
from rounds import infer_rounds
from validate import fit_tabpfn, load_feats, to_canonical
from validate_rounds import PCOLS, decay_weight, ko_folds, per_match_ll

HALF_LIFE, START_YEAR = 8.0, 2002
MODEL_FEATURES = list(FEATURES) + RECENT_H2H_FEATURES
KEY = ["instance", "round", "home_team", "away_team"]

# Bare filenames resolve from the tabpfn cache dir; the package infers the version from the name.
# v3 is what model_path="auto" loads today, so it is the production reference.
MODELS = {
    "v2.5": "tabpfn-v2.5-classifier-v2.5_default.ckpt",
    "v2.6": "tabpfn-v2.6-classifier-v2.6_default.ckpt",
    "v3":   "tabpfn-v3-classifier-v3_default.ckpt",
}


def wll(df):
    return float(np.average(per_match_ll(df), weights=df["weight"].to_numpy()))


def paired(a, b):
    """Weighted mean per-match log-loss difference a - b, with a bootstrap CI (negative = a better)."""
    a, b = a.set_index(KEY).sort_index(), b.set_index(KEY).sort_index()
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    d, w = per_match_ll(a) - per_match_ll(b), a["weight"].to_numpy()
    rng = np.random.default_rng(0)
    s = [np.average(d[i], weights=w[i]) for i in (rng.integers(0, len(d), len(d)) for _ in range(2000))]
    return float(np.average(d, weights=w)), np.percentile(s, 2.5), np.percentile(s, 97.5)


def fit_predict(train, test, cols, model_path):
    """Fit one TabPFN per distinct per_team context in this round and predict its fixtures."""
    groups = {}
    for idx, fx in test.iterrows():
        _, sig = per_team(train, fx, MAX_TRAIN)
        groups.setdefault(sig, []).append(idx)
    out = {}
    for sig, idxs in groups.items():
        ctx, _ = per_team(train, test.loc[idxs[0]], MAX_TRAIN)
        clf = fit_tabpfn(ctx, features=cols, n_estimators=8, model_path=model_path)
        P = to_canonical(clf.predict_proba(test.loc[idxs][cols].values), clf.classes_)
        for j, idx in enumerate(idxs):
            out[idx] = P[j]
    return out


def main():
    feats = add_recent_h2h(load_feats(False))
    feats["round"] = infer_rounds(feats)
    played = feats[feats["outcome"].notna()].copy()

    rows = []
    for inst, year, rnd, train, test in ko_folds(played, START_YEAR):
        w = decay_weight(year, HALF_LIFE)
        preds = {name: fit_predict(train, test, MODEL_FEATURES, path)
                 for name, path in MODELS.items()}
        for idx, fx in test.iterrows():
            base = {"instance": inst, "round": rnd, "home_team": fx["home_team"],
                    "away_team": fx["away_team"], "outcome": fx["outcome"], "weight": w}
            for name in MODELS:
                rows.append({**base, "scheme": name, **dict(zip(PCOLS, preds[name][idx]))})
            ens = np.mean([preds[n][idx] for n in MODELS], axis=0)   # equal-weight probability pool
            rows.append({**base, "scheme": "ens_mean", **dict(zip(PCOLS, ens))})
        print(f"  {inst:<22} {rnd:<12} n={len(test):>2} done", flush=True)

    oof = pd.DataFrame(rows)
    oof.to_csv("exp_modelver_oof.csv", index=False)
    n = oof[oof.scheme == "v3"].shape[0]

    print(f"\n=== recency-weighted log-loss ({n} KO matches, per_team + rh2h) ===")
    for s in list(MODELS) + ["ens_mean"]:
        print(f"  {s:<10} {wll(oof[oof.scheme == s]):.4f}")
    print("  (shipped per_team+rh2h single-model reference: 0.9492)")

    print("\n=== paired vs v3 (current default; negative = better than v3) ===")
    for s in ["v2.5", "v2.6", "ens_mean"]:
        m, lo, hi = paired(oof[oof.scheme == s], oof[oof.scheme == "v3"])
        print(f"  {s:<10} {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]")

    print("\n=== pairwise disagreement (mean L1 distance between prob vectors, max 2.0) ===")
    piv = {name: oof[oof.scheme == name].set_index(KEY)[PCOLS] for name in MODELS}
    names = list(MODELS)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = piv[names[i]].align(piv[names[j]], join="inner", axis=0)
            l1 = float(np.abs(a.to_numpy() - b.to_numpy()).sum(1).mean())
            print(f"  {names[i]} vs {names[j]}: {l1:.4f}")


if __name__ == "__main__":
    main()
