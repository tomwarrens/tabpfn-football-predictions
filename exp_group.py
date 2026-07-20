"""Cross-row group features A/B on the KO harness (features_group.py).

Unlike every prior within-team feature (trend, SoS, margin, squad, all null), these are
cross-sectional: they place a fixture's two teams inside the current population of active teams,
structure the per_team context does not hold. First test of population-level aggregates.

base      = MODEL_FEATURES (production, 30 feats)
confed    = + confederation matchup (same_confed + confed codes)          [the orthogonal, cheap idea]
groupelo  = + cross-row Elo aggregates (global pctile, gap-to-top10,       [the group-aggregate idea]
              confederation mean, team-minus-confed-mean)
all       = + both
Per_team context, recency-weighted, paired per-match, LOWCV wins. All feature sets share one
per_team context per fixture, so the deltas are strictly paired.

    uv run python exp_group.py
"""
import numpy as np
import pandas as pd

from context import per_team
from features_group import CONFED_FEATURES, GROUP_FEATURES, GROUPELO_FEATURES, add_group_features
from features_h2h import add_recent_h2h
from predict import MAX_TRAIN, MODEL_FEATURES
from rounds import infer_rounds
from validate import fit_tabpfn, load_feats, to_canonical
from validate_rounds import PCOLS, decay_weight, ko_folds, per_match_ll

HALF_LIFE, START_YEAR = 8.0, 2002
SCHEMES = {
    "base": list(MODEL_FEATURES),
    "confed": list(MODEL_FEATURES) + CONFED_FEATURES,
    "groupelo": list(MODEL_FEATURES) + GROUPELO_FEATURES,
    "all": list(MODEL_FEATURES) + GROUP_FEATURES,
}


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
        da = oof[(oof.scheme == a) & (oof.instance == inst)]
        db = oof[(oof.scheme == b) & (oof.instance == inst)]
        if not len(da):
            continue
        tot += 1
        wins += wll(da) < wll(db)
    return wins, tot


def predict_sets(train, test):
    """{scheme: {idx: proba}}; per_team context fit once per signature, every feature set on it."""
    groups = {}
    for idx, fx in test.iterrows():
        _, sig = per_team(train, fx, MAX_TRAIN)
        groups.setdefault(sig, []).append(idx)
    out = {s: {} for s in SCHEMES}
    for idxs in groups.values():
        ctx, _ = per_team(train, test.loc[idxs[0]], MAX_TRAIN)
        sub = test.loc[idxs]
        for s, cols in SCHEMES.items():
            clf = fit_tabpfn(ctx, features=cols, n_estimators=8)
            P = to_canonical(clf.predict_proba(sub[cols].values), clf.classes_)
            for j, idx in enumerate(idxs):
                out[s][idx] = P[j]
    return out


def main():
    feats = add_group_features(add_recent_h2h(load_feats(False)))
    feats["round"] = infer_rounds(feats)
    played = feats[feats["outcome"].notna()].copy()

    rows = []
    for inst, year, rnd, train, test in ko_folds(played, START_YEAR):
        w = decay_weight(year, HALF_LIFE)
        preds = predict_sets(train, test)
        for idx, fx in test.iterrows():
            base = {"instance": inst, "round": rnd, "home_team": fx["home_team"],
                    "away_team": fx["away_team"], "outcome": fx["outcome"], "weight": w}
            for s in SCHEMES:
                rows.append({**base, "scheme": s, **dict(zip(PCOLS, preds[s][idx]))})
        print(f"  {inst:<22} {rnd:<12} n={len(test):>2} done", flush=True)

    oof = pd.DataFrame(rows)
    oof.to_csv("exp_group_oof.csv", index=False)
    print("\n=== cross-row group features vs base (181 KO matches) ===")
    for s in ["base", "confed", "groupelo", "all"]:
        print(f"  {s:<9} {wll(oof[oof.scheme == s]):.4f}")
    print("\n(negative paired = group features beat base)")
    for s in ("confed", "groupelo", "all"):
        mu, lo, hi = paired(oof[oof.scheme == s], oof[oof.scheme == "base"])
        wn, t = inst_wins(oof, s, "base")
        print(f"  {s:<9} - base: {mu:+.4f}  [{lo:+.4f}, {hi:+.4f}]   beats in {wn}/{t}")


if __name__ == "__main__":
    main()
