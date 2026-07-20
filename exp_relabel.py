"""Stage 2: does retraining the per_team context on 90-MINUTE labels help on the honest
(90-min-scored) knockout backtest?

Relabels every reconstructable extra-time knockout in the training pool from win/loss to draw
(ninety.py: penalties already draw, >=100' ET goals, and 8 curated golden-goal games), leaving the
features (Elo/form, still ET-based) untouched, so this isolates the effect of the classification
LABEL. Both the training context and the test labels are 90-minute. Baseline = the ET-trained v3
predictions (exp_modelver_oof.csv) scored against the same 90-minute labels.

    uv run python exp_relabel.py
"""
import numpy as np
import pandas as pd

import ninety
from context import per_team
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


def main():
    feats = add_recent_h2h(build_features(load_data()))
    feats["round"] = infer_rounds(feats)
    feats["datestr"] = feats["date"].dt.strftime("%Y-%m-%d")

    tab = ninety.ninety_table().rename(columns={"date": "datestr"})
    tab = tab[["datestr", "home_team", "away_team", "outcome90"]].drop_duplicates(
        ["datestr", "home_team", "away_team"])
    feats = feats.merge(tab, on=["datestr", "home_team", "away_team"], how="left")
    # keep original outcome wherever the 90-min result is not reconstructable
    feats["outcome90"] = feats["outcome90"].where(feats["outcome90"].notna(), feats["outcome"])

    played = feats[feats["outcome"].notna()].copy()
    n_changed = int((played["outcome"] != played["outcome90"]).sum())
    print(f"pool games: {len(played)} | outcomes relabeled to 90-min draws: {n_changed}")

    played90 = played.copy()
    played90["outcome"] = played90["outcome90"]     # context AND test labels both 90-minute

    rows = []
    for inst, year, rnd, train, test in ko_folds(played90, START_YEAR):
        w = decay_weight(year, HALF_LIFE)
        preds = fit_predict(train, test, MODEL_FEATURES)
        for idx, fx in test.iterrows():
            rows.append({"scheme": "train90", "instance": inst, "round": rnd,
                         "home_team": fx["home_team"], "away_team": fx["away_team"],
                         "outcome": fx["outcome"], "weight": w, **dict(zip(PCOLS, preds[idx]))})
        print(f"  {inst:<22} {rnd:<12} n={len(test):>2} done", flush=True)
    s2 = pd.DataFrame(rows)
    s2.to_csv("exp_relabel_oof.csv", index=False)

    # baseline: ET-trained v3 preds, re-scored on the same 90-minute labels
    base = pd.read_csv("exp_modelver_oof.csv")
    base = base[base.scheme == "v3"].copy()
    o90 = s2.set_index(KEY)["outcome"]
    base = base.set_index(KEY)
    base["outcome"] = o90.reindex(base.index)
    base = base.dropna(subset=["outcome"]).reset_index()

    print(f"\n=== honest (90-min-scored) KO log-loss, {len(s2)} games ===")
    print(f"  ET-trained  (baseline) : {wll(base):.4f}")
    print(f"  90-min-trained (Stage2): {wll(s2):.4f}")
    m, lo, hi = paired(s2, base)
    print(f"  paired train90 - ET    : {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]  (negative = relabel helps)")

    # draw-mass diagnostic
    bkey = base.set_index(KEY); skey = s2.set_index(KEY)
    flip = skey.index[skey["outcome"] == "draw"]                       # 90-min draws among tests
    allko = skey.index
    print("\n=== mean p_draw (did retraining raise draw mass?) ===")
    print(f"  all {len(allko)} KO tests : ET {bkey.loc[allko,'p_draw'].mean():.3f} -> 90min {skey.loc[allko,'p_draw'].mean():.3f}")
    print(f"  {len(flip)} true 90-min draws : ET {bkey.loc[flip,'p_draw'].mean():.3f} -> 90min {skey.loc[flip,'p_draw'].mean():.3f}")

    print("\n=== per-round honest log-loss ===")
    for r in ["R16", "QF", "SF", "third_place", "final"]:
        b = base[base["round"] == r]; s = s2[s2["round"] == r]
        if len(s):
            print(f"  {r:<12} n={len(s):>3}  ET {wll(b):.4f} -> 90min {wll(s):.4f}")


if __name__ == "__main__":
    main()
