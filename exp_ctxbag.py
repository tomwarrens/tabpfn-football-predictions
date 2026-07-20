"""Bagged context ensemble: fit TabPFN on several *different contexts* of the same data
(per_team, similarity kNN, recent tail), all on the same MODEL_FEATURES, and pool their
probabilities. Unlike the per_team+Elo ensemble (two correlated strength models, null), the
members here share a model but see different training rows, so their errors can decorrelate
and bagging can cut variance below the single per_team context. Paired, recency-weighted on the
KO harness. Equal weights only (LOWCV-optimised weights were unstable/worse in ensemble.py).

Members:  per_team (production), similarity (kNN-4000), recent (tail)
Pools:    bag3 = all three; bag2 = per_team+similarity;  linear (mean) and log (geom-mean) each
Baseline: per_team alone (the production single-context model)

    uv run python exp_ctxbag.py
"""
import numpy as np
import pandas as pd

from context import per_team, recent, similarity
from features_h2h import RECENT_H2H_FEATURES, add_recent_h2h
from predict import FEATURES, MAX_TRAIN
from rounds import infer_rounds
from validate import fit_tabpfn, load_feats, to_canonical
from validate_rounds import PCOLS, decay_weight, ko_folds, per_match_ll

HALF_LIFE, START_YEAR = 8.0, 2002
COLS = list(FEATURES) + RECENT_H2H_FEATURES
MEMBERS = {"per_team": per_team, "similarity": similarity, "recent": recent}
FLOOR = 1e-4


def wll(df):
    return float(np.average(per_match_ll(df), weights=df["weight"].to_numpy())) if len(df) else float("nan")


def paired(a, b):
    key = ["instance", "round", "home_team", "away_team"]
    a, b = a.set_index(key).sort_index(), b.set_index(key).sort_index()
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    d, w = per_match_ll(a) - per_match_ll(b), a["weight"].to_numpy()
    rng = np.random.default_rng(0)
    s = [np.average(d[i], weights=w[i]) for i in (rng.integers(0, len(d), len(d)) for _ in range(2000))]
    return float(np.average(d, weights=w)), np.percentile(s, 2.5), np.percentile(s, 97.5)


def inst_wins(oof, a, b):
    wins = tot = 0
    for inst in oof["instance"].unique():
        da, db = oof[(oof.scheme == a) & (oof.instance == inst)], oof[(oof.scheme == b) & (oof.instance == inst)]
        if not len(da):
            continue
        tot += 1
        wins += wll(da) < wll(db)
    return wins, tot


def predict_member(train, test, selector):
    """{idx: proba} for one context selector; fixtures sharing a context signature fit once."""
    groups = {}
    for idx, fx in test.iterrows():
        _, sig = selector(train, fx, MAX_TRAIN)
        groups.setdefault(sig, []).append(idx)
    out = {}
    for idxs in groups.values():
        ctx, _ = selector(train, test.loc[idxs[0]], MAX_TRAIN)
        clf = fit_tabpfn(ctx, features=COLS, n_estimators=8)
        P = to_canonical(clf.predict_proba(test.loc[idxs][COLS].values), clf.classes_)
        for j, idx in enumerate(idxs):
            out[idx] = P[j]
    return out


def lin(ps):
    p = np.mean(ps, axis=0)
    return p / p.sum()


def logpool(ps):
    L = np.mean([np.log(np.clip(p, FLOOR, 1.0)) for p in ps], axis=0)
    e = np.exp(L)
    return e / e.sum()


def main():
    feats = add_recent_h2h(load_feats(False))
    feats["round"] = infer_rounds(feats)
    played = feats[feats["outcome"].notna()].copy()

    rows = []
    for inst, year, rnd, train, test in ko_folds(played, START_YEAR):
        w = decay_weight(year, HALF_LIFE)
        m = {name: predict_member(train, test, sel) for name, sel in MEMBERS.items()}
        for idx, fx in test.iterrows():
            pt, si, rc = m["per_team"][idx], m["similarity"][idx], m["recent"][idx]
            preds = {
                "per_team": pt, "similarity": si, "recent": rc,
                "bag3_lin": lin([pt, si, rc]), "bag3_log": logpool([pt, si, rc]),
                "bag2_lin": lin([pt, si]), "bag2_log": logpool([pt, si]),
            }
            base = {"instance": inst, "round": rnd, "home_team": fx["home_team"],
                    "away_team": fx["away_team"], "outcome": fx["outcome"], "weight": w}
            for name, p in preds.items():
                rows.append({**base, "scheme": name, **dict(zip(PCOLS, p))})
        print(f"  {inst:<22} {rnd:<12} n={len(test):>2} done", flush=True)

    oof = pd.DataFrame(rows)
    oof.to_csv("exp_ctxbag_oof.csv", index=False)
    order = ["per_team", "similarity", "recent", "bag2_lin", "bag2_log", "bag3_lin", "bag3_log"]
    print("\n=== bagged context ensemble vs per_team (181 KO matches) ===")
    for s in order:
        print(f"  {s:<11} {wll(oof[oof.scheme == s]):.4f}")
    print("\n(negative paired = bag beats single per_team context)")
    for s in ("bag2_lin", "bag2_log", "bag3_lin", "bag3_log"):
        mu, lo, hi = paired(oof[oof.scheme == s], oof[oof.scheme == "per_team"])
        wn, t = inst_wins(oof, s, "per_team")
        print(f"  {s:<9} - per_team: {mu:+.4f}  [{lo:+.4f}, {hi:+.4f}]   beats in {wn}/{t}")


if __name__ == "__main__":
    main()
