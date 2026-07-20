"""Robustness pass on the confederation-matchup lead (the one non-null signal from exp_group).

exp_group showed same_confed + confed codes improving on inter-confederation KO matches
(-0.0167 on WC inter-confed, n=61, CI touching 0), while the cross-row Elo aggregates were null.
This firms it up three ways:
  1. Encoding: split the effect into flag (same_confed only) vs codes (confed identities) vs both,
     to learn whether the signal is "cross-confed is just more uncertain" or "systematic per-confed
     bias Elo misses" (the theorised mechanism -> codes should carry it).
  2. Power: the KO harness now includes Confederations Cup KO (2003-2017), every game
     inter-confederation, lifting inter-confed n from 69 to ~89.
  3. Downside: report the intra-confederation slice, where the features are near-constant and could
     add noise, to check shipping them doesn't hurt same-confed matches.

base   = MODEL_FEATURES (production, 30 feats)
flag   = + same_confed                              (1)
codes  = + home_confed_code, away_confed_code       (2)
confed = + same_confed + both codes                 (3)

    uv run python exp_confed.py
"""
import numpy as np
import pandas as pd

from context import per_team
from features_group import CONFED, add_group_features
from features_h2h import add_recent_h2h
from predict import MAX_TRAIN, MODEL_FEATURES
from rounds import infer_rounds
from validate import fit_tabpfn, load_feats, to_canonical
from validate_rounds import PCOLS, decay_weight, ko_folds, per_match_ll

HALF_LIFE, START_YEAR = 8.0, 2002
SCHEMES = {
    "base": list(MODEL_FEATURES),
    "flag": list(MODEL_FEATURES) + ["same_confed"],
    "codes": list(MODEL_FEATURES) + ["home_confed_code", "away_confed_code"],
    "confed": list(MODEL_FEATURES) + ["same_confed", "home_confed_code", "away_confed_code"],
}
KEY = ["instance", "round", "home_team", "away_team"]


def wll(df):
    return float(np.average(per_match_ll(df), weights=df["weight"].to_numpy())) if len(df) else float("nan")


def paired_on(oof, a, b, sub=None):
    """Paired weighted delta a-b, optionally restricted to a set of match-key tuples."""
    A, B = oof[oof.scheme == a].set_index(KEY).sort_index(), oof[oof.scheme == b].set_index(KEY).sort_index()
    idx = A.index.intersection(B.index)
    if sub is not None:
        idx = idx.intersection(sub)
    if len(idx) < 5:
        return None
    A, B = A.loc[idx], B.loc[idx]
    d, w = per_match_ll(A) - per_match_ll(B), A["weight"].to_numpy()
    rng = np.random.default_rng(0)
    s = [np.average(d[i], weights=w[i]) for i in (rng.integers(0, len(d), len(d)) for _ in range(2000))]
    return len(idx), float(np.average(d, weights=w)), np.percentile(s, 2.5), np.percentile(s, 97.5)


def predict_sets(train, test):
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
        print(f"  {inst:<24} {rnd:<12} n={len(test):>2} done", flush=True)

    oof = pd.DataFrame(rows)
    oof.to_csv("exp_confed_oof.csv", index=False)

    # slices for the report
    b = oof[oof.scheme == "base"].copy()
    def confed_of(t): return CONFED.get(t)
    b["inter"] = [confed_of(h) != confed_of(a) and confed_of(h) is not None and confed_of(a) is not None
                  for h, a in zip(b.home_team, b.away_team)]
    b["is_wc"] = b.instance.str.contains("FIFA World Cup")
    ks = lambda m: set(map(tuple, b[m][KEY].values))
    slices = {"ALL KO": None, "WC KO": ks(b.is_wc), "inter-confed": ks(b.inter),
              "WC & inter-confed": ks(b.is_wc & b.inter), "intra-confed (downside)": ks(~b.inter)}

    print(f"\n=== confed encodings vs base ({b.shape[0]} KO matches, incl. Confederations Cup) ===")
    for s in SCHEMES:
        print(f"  {s:<8} {wll(oof[oof.scheme == s]):.4f}")

    print("\n(negative = better than base; sliced to where confederation carries information)")
    for label, sub in slices.items():
        n = len(sub) if sub is not None else b.shape[0]
        print(f"\n--- {label} (n={n}) ---")
        for s in ("flag", "codes", "confed"):
            r = paired_on(oof, s, "base", sub)
            if r:
                print(f"   {s:<7} - base: {r[1]:+.4f}  [{r[2]:+.4f}, {r[3]:+.4f}]  (n={r[0]})")


if __name__ == "__main__":
    main()
