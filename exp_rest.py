"""A/B: do rest / fatigue features add anything over the production set on the KO harness with
per_team context? Second orthogonal-to-strength lever after travel (which was null). Paired,
recency-weighted, same skeleton as exp_travel.py.

Each block is tested alone and together, so a real signal in one is not diluted by a dead one:
  base          = MODEL_FEATURES (production)
  base+rest     = base + rest-days block
  base+prevet   = base + previous-round extra-time/penalties block
  base+cummin   = base + cumulative-minutes block
  base+all      = base + all nine rest features
  base+lite     = base + the three home-vs-away diffs only

    uv run python exp_rest.py
"""
import numpy as np
import pandas as pd

from context import per_team
from features_h2h import RECENT_H2H_FEATURES, add_recent_h2h
from features_rest import (REST_CUMMIN, REST_DAYS, REST_FEATURES, REST_LITE,
                           REST_PREVET, add_rest)
from predict import FEATURES, MAX_TRAIN
from rounds import infer_rounds
from validate import fit_tabpfn, load_feats, to_canonical
from validate_rounds import PCOLS, decay_weight, ko_folds, per_match_ll

HALF_LIFE, START_YEAR = 8.0, 2002
BASE = list(FEATURES) + RECENT_H2H_FEATURES
VARIANTS = {"base": BASE,
            "base+rest": BASE + REST_DAYS,
            "base+prevet": BASE + REST_PREVET,
            "base+cummin": BASE + REST_CUMMIN,
            "base+all": BASE + REST_FEATURES,
            "base+lite": BASE + REST_LITE}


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


def fit_predict(train, test, cols):
    groups = {}
    for idx, fx in test.iterrows():
        _, sig = per_team(train, fx, MAX_TRAIN)
        groups.setdefault(sig, []).append(idx)
    out = {}
    for idxs in groups.values():
        ctx, _ = per_team(train, test.loc[idxs[0]], MAX_TRAIN)
        clf = fit_tabpfn(ctx, features=cols, n_estimators=8)
        P = to_canonical(clf.predict_proba(test.loc[idxs][cols].values), clf.classes_)
        for j, idx in enumerate(idxs):
            out[idx] = P[j]
    return out


def main():
    feats = add_rest(add_recent_h2h(load_feats(False)))
    feats["round"] = infer_rounds(feats)
    played = feats[feats["outcome"].notna()].copy()

    rows = []
    for inst, year, rnd, train, test in ko_folds(played, START_YEAR):
        w = decay_weight(year, HALF_LIFE)
        preds = {name: fit_predict(train, test, cols) for name, cols in VARIANTS.items()}
        for idx, fx in test.iterrows():
            base = {"instance": inst, "round": rnd, "home_team": fx["home_team"],
                    "away_team": fx["away_team"], "outcome": fx["outcome"], "weight": w}
            for name in VARIANTS:
                rows.append({**base, "scheme": name, **dict(zip(PCOLS, preds[name][idx]))})
        print(f"  {inst:<22} {rnd:<12} n={len(test):>2} done", flush=True)

    oof = pd.DataFrame(rows)
    oof.to_csv("exp_rest_oof.csv", index=False)
    n_ko = len(oof[oof.scheme == "base"])
    print(f"\n=== rest/fatigue features vs production base ({n_ko} KO matches, per_team context) ===")
    for s in VARIANTS:
        print(f"  {s:<12} {wll(oof[oof.scheme == s]):.4f}")
    for s in ("base+rest", "base+prevet", "base+cummin", "base+all", "base+lite"):
        m, lo, hi = paired(oof[oof.scheme == s], oof[oof.scheme == "base"])
        w, t = inst_wins(oof, s, "base")
        print(f"\npaired {s:<12} - base: {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]  (negative = helps)  beats base {w}/{t}")

    print("\n=== per-round (base -> base+all) ===")
    for rnd in ["R16", "QF", "SF", "third_place", "final"]:
        b = oof[(oof.scheme == "base") & (oof["round"] == rnd)]
        a = oof[(oof.scheme == "base+all") & (oof["round"] == rnd)]
        if len(a):
            print(f"  {rnd:<12} n={len(a):>3}  {wll(b):.4f} -> {wll(a):.4f}")


if __name__ == "__main__":
    main()
