"""Does raising TabPFN n_estimators past 8 help? n_estimators IS TabPFN's internal
preprocessing/rotation ensemble (feature rotations, permutations, power transforms averaged
across estimators), so this probes the Kaggle-style input-preprocessing-bag idea for free: if
more internal estimators do nothing, external preprocessing bags won't either.

Config = production per_team context + recent-h2h (k=5), v3. The n=8 predictions are reused from
exp_modelver_oof.csv (identical config, random_state=42); only n=32 is fit here.

    uv run python exp_nest.py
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
BIG = 32


def wll(df):
    return float(np.average(per_match_ll(df), weights=df["weight"].to_numpy()))


def paired(a, b):
    """Weighted mean per-match log-loss difference a - b with a bootstrap CI (negative = a better)."""
    a, b = a.set_index(KEY).sort_index(), b.set_index(KEY).sort_index()
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    d, w = per_match_ll(a) - per_match_ll(b), a["weight"].to_numpy()
    rng = np.random.default_rng(0)
    s = [np.average(d[i], weights=w[i]) for i in (rng.integers(0, len(d), len(d)) for _ in range(2000))]
    return float(np.average(d, weights=w)), np.percentile(s, 2.5), np.percentile(s, 97.5)


def fit_predict(train, test, cols, n_estimators):
    groups = {}
    for idx, fx in test.iterrows():
        _, sig = per_team(train, fx, MAX_TRAIN)
        groups.setdefault(sig, []).append(idx)
    out = {}
    for sig, idxs in groups.items():
        ctx, _ = per_team(train, test.loc[idxs[0]], MAX_TRAIN)
        clf = fit_tabpfn(ctx, features=cols, n_estimators=n_estimators)
        P = to_canonical(clf.predict_proba(test.loc[idxs][cols].values), clf.classes_)
        for j, idx in enumerate(idxs):
            out[idx] = P[j]
    return out


def main():
    n8 = pd.read_csv("exp_modelver_oof.csv")
    n8 = n8[n8.scheme == "v3"].copy()
    n8["scheme"] = "n8"

    feats = add_recent_h2h(load_feats(False))
    feats["round"] = infer_rounds(feats)
    played = feats[feats["outcome"].notna()].copy()

    rows = []
    for inst, year, rnd, train, test in ko_folds(played, START_YEAR):
        w = decay_weight(year, HALF_LIFE)
        preds = fit_predict(train, test, MODEL_FEATURES, BIG)
        for idx, fx in test.iterrows():
            rows.append({"scheme": f"n{BIG}", "instance": inst, "round": rnd,
                         "home_team": fx["home_team"], "away_team": fx["away_team"],
                         "outcome": fx["outcome"], "weight": w,
                         **dict(zip(PCOLS, preds[idx]))})
        print(f"  {inst:<22} {rnd:<12} n={len(test):>2} done", flush=True)

    big = pd.DataFrame(rows)
    oof = pd.concat([n8[big.columns], big], ignore_index=True)
    oof.to_csv("exp_nest_oof.csv", index=False)

    n = oof[oof.scheme == "n8"].shape[0]
    print(f"\n=== recency-weighted log-loss ({n} KO matches, per_team + rh2h, v3) ===")
    for s in ["n8", f"n{BIG}"]:
        print(f"  {s:<6} {wll(oof[oof.scheme == s]):.4f}")
    m, lo, hi = paired(oof[oof.scheme == f"n{BIG}"], oof[oof.scheme == "n8"])
    print(f"\npaired n{BIG} - n8: {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]  (negative = more estimators helps)")


if __name__ == "__main__":
    main()
