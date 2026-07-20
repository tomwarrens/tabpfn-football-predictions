"""Follow-up (the original question): compute Elo / form / goal features from 90-MINUTE scores
rather than the extra-time-inclusive scores. Every extra-time knockout has its score set to the
level 90-minute score, so its Elo update becomes a draw (s=0.5, gd=0) and its form/goal windows use
the 90-minute goals. This is a SUPERSET of the shipped relabel (which moved only the label): here
both the features and the label are 90-minute.

Baseline for the paired test is the shipped V1 (exp_relabel_oof.csv): 90-minute labels but ET-based
features. Both scored on 90-minute labels, so the only difference is the feature scores.

    uv run python exp_elo90.py
"""
import numpy as np
import pandas as pd

import ninety
from ninety import relabel_90min
from context import per_team
from features_group import add_confed_matchup
from features_h2h import RECENT_H2H_FEATURES, add_recent_h2h
from predict import FEATURES, MAX_TRAIN, build_features, load_data
from rounds import infer_rounds
from validate import fit_tabpfn, to_canonical
from validate_rounds import PCOLS, decay_weight, ko_folds, per_match_ll

HALF_LIFE, START_YEAR = 8.0, 2002
MODEL_FEATURES = list(FEATURES) + RECENT_H2H_FEATURES
KEY = ["instance", "round", "home_team", "away_team"]


def wll(df):
    return float(np.average(per_match_ll(df), weights=df["weight"].to_numpy()))


def paired(a, b):
    a, b = a.set_index(KEY).sort_index(), b.set_index(KEY).sort_index()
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


def load_90min():
    """results with extra-time knockouts set to their level 90-minute score (features become 90-min).
    Only et_goal games with reliable coverage are changed; penalties are already level, regulation
    unchanged. Outcome is re-derived from the modified scores."""
    df = load_data()
    tab = ninety.ninety_table()
    lvl = {(t.date, t.home_team, t.away_team): int(max(t.score90_h, t.score90_a))
           for t in tab.itertuples()
           if t.et_kind in ("et_goal_clear", "et_goal_verified") and t.covered}
    ds = df["date"].dt.strftime("%Y-%m-%d")
    hs, as_ = df.columns.get_loc("home_score"), df.columns.get_loc("away_score")
    n = 0
    for i, k in enumerate(zip(ds, df["home_team"], df["away_team"])):
        if k in lvl:
            df.iat[i, hs] = lvl[k]; df.iat[i, as_] = lvl[k]; n += 1
    df["outcome"] = np.select([df.home_score > df.away_score, df.home_score < df.away_score],
                              ["home_win", "away_win"], default="draw")
    df.loc[df.home_score.isna(), "outcome"] = np.nan
    print(f"extra-time knockouts set to level 90-min score: {n}")
    return df


def main():
    feats = add_confed_matchup(add_recent_h2h(build_features(load_90min())))
    feats = relabel_90min(feats)     # identical 90-min labels to V1; only the feature scores differ
    feats["round"] = infer_rounds(feats)
    played = feats[feats["outcome"].notna()].copy()

    rows = []
    for inst, year, rnd, train, test in ko_folds(played, START_YEAR):
        w = decay_weight(year, HALF_LIFE)
        preds = fit_predict(train, test, MODEL_FEATURES)
        for idx, fx in test.iterrows():
            rows.append({"scheme": "elo90", "instance": inst, "round": rnd,
                         "home_team": fx["home_team"], "away_team": fx["away_team"],
                         "outcome": fx["outcome"], "weight": w, **dict(zip(PCOLS, preds[idx]))})
        print(f"  {inst:<22} {rnd:<12} n={len(test):>2} done", flush=True)
    s2 = pd.DataFrame(rows)
    s2.to_csv("exp_elo90_oof.csv", index=False)

    base = pd.read_csv("exp_relabel_oof.csv")     # V1: 90-min labels, ET features
    si, bi = s2.set_index(KEY), base.set_index(KEY)
    common = si.index.intersection(bi.index)
    sc, bc = si.loc[common], bi.loc[common]
    # score both on the same 90-min labels (identical for common games)
    bc = bc.copy(); bc["outcome"] = sc["outcome"]
    print(f"\n=== honest (90-min-scored) KO log-loss, {len(common)} common games ===")
    print(f"  V1  label-only (ET features)   : {wll(bc):.4f}")
    print(f"  V2  Elo/features on 90-min      : {wll(sc):.4f}")
    m, lo, hi = paired(sc, bc)
    print(f"  paired V2 - V1                  : {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]  (negative = 90-min features help)")

    print("\n=== per-round (V1 -> V2) ===")
    for rnd in ["R16", "QF", "SF", "third_place", "final"]:
        b = bc[bc["round"] == rnd]; s = sc[sc["round"] == rnd]
        if len(s):
            print(f"  {rnd:<12} n={len(s):>3}  {wll(b):.4f} -> {wll(s):.4f}")


if __name__ == "__main__":
    main()
