"""A/B: does dropping each team's final-matchday (stale) group games from its per_team
context improve knockout prediction? Cheap proxy for the relevance-weighting idea, scored on
the round-by-round harness. (Note: this cleans the *context exemplars*, not the fixture's own
form features; a fuller test would recompute the form windows.)

    uv run python exp_relevance.py
"""
import numpy as np
import pandas as pd

from context import per_team
from predict import FEATURES, MAX_TRAIN
from relevance import final_matchday_mask
from rounds import infer_rounds
from validate import b_elo, fit_tabpfn, load_feats, to_canonical
from validate_rounds import LABELS, PCOLS, decay_weight, ko_folds, per_match_ll

HALF_LIFE, START_YEAR = 8.0, 2002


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


def fit_predict(tr, test, sig_cache):
    groups = {}
    for idx, fx in test.iterrows():
        _, sig = per_team(tr, fx, MAX_TRAIN)
        groups.setdefault(sig, []).append(idx)
    out = {}
    for sig, idxs in groups.items():
        ctx, _ = per_team(tr, test.loc[idxs[0]], MAX_TRAIN)
        clf = fit_tabpfn(ctx, features=FEATURES, n_estimators=8)
        P = to_canonical(clf.predict_proba(test.loc[idxs][FEATURES].values), clf.classes_)
        for j, idx in enumerate(idxs):
            out[idx] = P[j]
    return out


def main():
    feats = load_feats(False)
    feats["round"] = infer_rounds(feats)
    feats["dead"] = final_matchday_mask(feats)
    played = feats[feats["outcome"].notna()].copy()
    print(f"final-matchday group games flagged: {int(feats['dead'].sum())} "
          f"({int(played['dead'].sum())} among played)")

    folds = ko_folds(played, START_YEAR)
    rows = []
    for inst, year, rnd, train, test in folds:
        w = decay_weight(year, HALF_LIFE)
        variants = {"per_team": train, "per_team_clean": train[~train["dead"]]}
        preds = {name: fit_predict(tr, test, {}) for name, tr in variants.items()}
        elo = b_elo(train.tail(MAX_TRAIN), test)
        for j, (idx, fx) in enumerate(test.iterrows()):
            base = {"instance": inst, "round": rnd, "home_team": fx["home_team"],
                    "away_team": fx["away_team"], "outcome": fx["outcome"], "weight": w}
            for name in variants:
                rows.append({**base, "scheme": name, **dict(zip(PCOLS, preds[name][idx]))})
            rows.append({**base, "scheme": "elo", **dict(zip(PCOLS, elo[j]))})
        print(f"  {inst:<22} {rnd:<12} n={len(test):>2} done")

    oof = pd.DataFrame(rows)
    print("\n=== recency-weighted log-loss (181 KO matches, cutoff 2002, half-life 8y) ===")
    for s in ["per_team", "per_team_clean", "elo"]:
        print(f"  {s:<16} {wll(oof[oof.scheme == s]):.4f}")
    m, lo, hi = paired(oof[oof.scheme == "per_team_clean"], oof[oof.scheme == "per_team"])
    print(f"\npaired per_team_clean - per_team: {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]  "
          f"(negative = cleaning helps; CI excluding 0 = real)")


if __name__ == "__main__":
    main()
