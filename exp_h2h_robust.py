"""Robustness of the recent-h2h lead: window sweep (last 3/5/10), per-round breakdown, and a
leave-one-tournament-out check that base+rh2h would actually be picked over base.

    uv run python exp_h2h_robust.py
"""
from collections import defaultdict

import numpy as np
import pandas as pd

from context import per_team
from predict import FEATURES, MAX_TRAIN
from rounds import KO_ROUNDS, infer_rounds
from validate import fit_tabpfn, load_feats, to_canonical
from validate_rounds import PCOLS, decay_weight, ko_folds, per_match_ll

HALF_LIFE, START_YEAR = 8.0, 2002


def rh2h_cols(df, k):
    h2h = defaultdict(list)
    n, wr, gd, gdr = [], [], [], []
    for r in df.itertuples():
        m = h2h[tuple(sorted((r.home_team, r.away_team)))][-k:]
        if not m:
            n.append(0); wr.append(0.5); gd.append(0.0); gdr.append(0.0)
        else:
            c = len(m); gds = np.array([g if h == r.home_team else -g for h, g, _ in m], float)
            n.append(c); wr.append(sum(w == r.home_team for _, _, w in m) / c)
            gd.append(float(gds.mean())); gdr.append(float(np.average(gds, weights=np.arange(1, c + 1))))
        if not np.isnan(r.home_score):
            g = r.home_score - r.away_score
            win = r.home_team if g > 0 else (r.away_team if g < 0 else "draw")
            h2h[tuple(sorted((r.home_team, r.away_team)))].append((r.home_team, g, win))
    return pd.DataFrame({f"rh2h{k}_n": n, f"rh2h{k}_wr": wr, f"rh2h{k}_gd": gd, f"rh2h{k}_gdr": gdr},
                        index=df.index)


def wll(df):
    return float(np.average(per_match_ll(df), weights=df["weight"].to_numpy()))


def paired(a, b):
    key = ["instance", "round", "home_team", "away_team"]
    a, b = a.set_index(key).sort_index(), b.set_index(key).sort_index()
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    d, w = per_match_ll(a) - per_match_ll(b), a["weight"].to_numpy()
    rng = np.random.default_rng(0)
    s = [np.average(d[i], weights=w[i]) for i in (rng.integers(0, len(d), len(d)) for _ in range(2000))]
    return float(np.average(d, weights=w)), np.percentile(s, 2.5), np.percentile(s, 97.5)


def fit_predict(train, test, cols):
    groups = {}
    for idx, fx in test.iterrows():
        _, sig = per_team(train, fx, MAX_TRAIN)
        groups.setdefault(sig, []).append(idx)
    out = {}
    for sig, idxs in groups.items():
        ctx, _ = per_team(train, test.loc[idxs[0]], MAX_TRAIN)
        clf = fit_tabpfn(ctx, features=cols, n_estimators=8)
        P = to_canonical(clf.predict_proba(test.loc[idxs][cols].values), clf.classes_)
        for j, idx in enumerate(idxs):
            out[idx] = P[j]
    return out


def main():
    feats = load_feats(False)
    for k in (3, 5, 10):
        feats = feats.join(rh2h_cols(feats, k))
    feats["round"] = infer_rounds(feats)
    played = feats[feats["outcome"].notna()].copy()

    variants = {"base": list(FEATURES)}
    for k in (3, 5, 10):
        variants[f"rh2h{k}"] = list(FEATURES) + [f"rh2h{k}_n", f"rh2h{k}_wr", f"rh2h{k}_gd", f"rh2h{k}_gdr"]

    rows = []
    for inst, year, rnd, train, test in ko_folds(played, START_YEAR):
        w = decay_weight(year, HALF_LIFE)
        preds = {name: fit_predict(train, test, cols) for name, cols in variants.items()}
        for idx, fx in test.iterrows():
            base = {"instance": inst, "round": rnd, "home_team": fx["home_team"],
                    "away_team": fx["away_team"], "outcome": fx["outcome"], "weight": w}
            for name in variants:
                rows.append({**base, "scheme": name, **dict(zip(PCOLS, preds[name][idx]))})
        print(f"  {inst:<22} {rnd:<12} n={len(test):>2} done")

    oof = pd.DataFrame(rows)
    oof.to_csv("exp_h2h_oof.csv", index=False)

    print("\n=== window sweep: recency-weighted log-loss + paired vs base (181 KO matches) ===")
    print(f"  {'base':<10} {wll(oof[oof.scheme == 'base']):.4f}")
    for k in (3, 5, 10):
        s = f"rh2h{k}"
        m, lo, hi = paired(oof[oof.scheme == s], oof[oof.scheme == "base"])
        print(f"  {s:<10} {wll(oof[oof.scheme == s]):.4f}   paired {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    print("\n=== per-round (base / rh2h5) ===")
    for r in [x for x in KO_ROUNDS if x in set(oof['round'])]:
        b = oof[(oof.scheme == 'base') & (oof['round'] == r)]
        h = oof[(oof.scheme == 'rh2h5') & (oof['round'] == r)]
        print(f"  {r:<12} {wll(b):.3f} / {wll(h):.3f}   (n={len(b)})")

    print("\n=== leave-one-tournament-out: does rh2h5 beat base on held-out tournaments? ===")
    wins = 0
    insts = sorted(oof['instance'].unique())
    for hi in insts:
        b = wll(oof[(oof.scheme == 'base') & (oof.instance == hi)])
        h = wll(oof[(oof.scheme == 'rh2h5') & (oof.instance == hi)])
        wins += h < b
    print(f"  rh2h5 better on {wins}/{len(insts)} tournaments")


if __name__ == "__main__":
    main()
