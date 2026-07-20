"""A/B: do compliant squad-strength features (avg age, avg caps, and their home-away diffs)
add anything over the production feature set, on the KO harness with per_team context? Paired,
recency-weighted. Same skeleton as exp_h2h.py / exp_margin.py.

    uv run python exp_squad.py
"""
import numpy as np
import pandas as pd

from context import per_team
from features_h2h import RECENT_H2H_FEATURES, add_recent_h2h
from features_squad import SQUAD_FEATURES, add_squad
from predict import FEATURES, MAX_TRAIN
from rounds import infer_rounds
from validate import fit_tabpfn, load_feats, to_canonical
from validate_rounds import PCOLS, decay_weight, ko_folds, per_match_ll

HALF_LIFE, START_YEAR = 8.0, 2002
BASE = list(FEATURES) + RECENT_H2H_FEATURES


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
    feats = add_squad(add_recent_h2h(load_feats(False)))
    feats["round"] = infer_rounds(feats)
    played = feats[feats["outcome"].notna()].copy()
    variants = {"base": BASE, "base+squad": BASE + SQUAD_FEATURES}

    rows = []
    for inst, year, rnd, train, test in ko_folds(played, START_YEAR):
        w = decay_weight(year, HALF_LIFE)
        preds = {name: fit_predict(train, test, cols) for name, cols in variants.items()}
        for idx, fx in test.iterrows():
            base = {"instance": inst, "round": rnd, "home_team": fx["home_team"],
                    "away_team": fx["away_team"], "outcome": fx["outcome"], "weight": w}
            for name in variants:
                rows.append({**base, "scheme": name, **dict(zip(PCOLS, preds[name][idx]))})
        print(f"  {inst:<22} {rnd:<12} n={len(test):>2} done", flush=True)

    oof = pd.DataFrame(rows)
    oof.to_csv("exp_squad_oof.csv", index=False)
    print("\n=== squad features vs production base (181 KO matches, per_team context) ===")
    for s in variants:
        print(f"  {s:<12} {wll(oof[oof.scheme == s]):.4f}")
    m, lo, hi = paired(oof[oof.scheme == "base+squad"], oof[oof.scheme == "base"])
    w, t = inst_wins(oof, "base+squad", "base")
    print(f"\npaired base+squad - base: {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]  (negative = squad helps)")
    print(f"beats base in {w}/{t} tournaments")


if __name__ == "__main__":
    main()
