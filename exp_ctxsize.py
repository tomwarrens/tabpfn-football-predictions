"""Context-SIZE sweep: small, query-local contexts vs the big generic pools used so far.

For each knockout fixture, retrieve the k nearest historical matches (standardized FEATURES,
candidate pool = all prior matches, not just the recent tail) and fit one TabPFN on just those
k rows. Sweep k small. Compare to the big-context schemes (recent ~10k, per_team ~5k) and Elo,
on the same recency-weighted round harness. Probabilities are floored at 1e-4 like production,
so tiny contexts that miss a class (e.g. no draws) are penalized honestly.

    uv run python exp_ctxsize.py
"""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from context import per_team
from predict import FEATURES, MAX_TRAIN
from rounds import infer_rounds
from validate import b_elo, fit_tabpfn, load_feats
from validate_rounds import PCOLS, decay_weight, ko_folds, per_match_ll

LABELS = ["home_win", "draw", "away_win"]
SIZES = [25, 50, 100, 200, 400]
HALF_LIFE, START_YEAR = 8.0, 2002


def canon(proba, classes, eps=1e-4):
    """Map a proba matrix to LABELS order, 0 for classes absent from the context, then floor
    and renormalize (mirrors production clip_normalize so missing-class contexts pay honestly)."""
    P = np.zeros((len(proba), 3))
    for ci, c in enumerate(classes):
        P[:, LABELS.index(c)] = proba[:, ci]
    P = np.clip(P, eps, 1.0)
    return P / P.sum(1, keepdims=True)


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


def row(scheme, inst, rnd, fx, p, w):
    return {"scheme": scheme, "instance": inst, "round": rnd, "home_team": fx["home_team"],
            "away_team": fx["away_team"], "outcome": fx["outcome"], "weight": w,
            **dict(zip(PCOLS, p))}


def main():
    feats = load_feats(False)
    feats["round"] = infer_rounds(feats)
    played = feats[feats["outcome"].notna()].copy()

    rows = []
    for inst, year, rnd, train, test in ko_folds(played, START_YEAR):
        w = decay_weight(year, HALF_LIFE)

        # --- small local kNN contexts: retrieve once (max size), slice per k ---
        X = np.nan_to_num(train[FEATURES].to_numpy(float))
        sc = StandardScaler().fit(X)
        nn = NearestNeighbors(n_neighbors=min(max(SIZES), len(train))).fit(sc.transform(X))
        Q = sc.transform(np.nan_to_num(test[FEATURES].to_numpy(float)))
        nbr = nn.kneighbors(Q, return_distance=False)
        for k in SIZES:
            for j, (_, fx) in enumerate(test.iterrows()):
                ctx = train.iloc[nbr[j][:k]]
                clf = fit_tabpfn(ctx, features=FEATURES, n_estimators=8)
                p = canon(clf.predict_proba(fx[FEATURES].to_numpy(float).reshape(1, -1)), clf.classes_)[0]
                rows.append(row(f"knn{k}", inst, rnd, fx, p, w))

        # --- big-context references ---
        rec = train.tail(MAX_TRAIN)
        clf = fit_tabpfn(rec, features=FEATURES, n_estimators=8)
        Pr = canon(clf.predict_proba(test[FEATURES].to_numpy(float)), clf.classes_)
        groups = {}
        for idx, fx in test.iterrows():
            _, sig = per_team(train, fx, MAX_TRAIN)
            groups.setdefault(sig, []).append(idx)
        pt = {}
        for idxs in groups.values():
            ctx, _ = per_team(train, test.loc[idxs[0]], MAX_TRAIN)
            c = fit_tabpfn(ctx, features=FEATURES, n_estimators=8)
            Pp = canon(c.predict_proba(test.loc[idxs][FEATURES].to_numpy(float)), c.classes_)
            for j, idx in enumerate(idxs):
                pt[idx] = Pp[j]
        elo = b_elo(rec, test)
        for j, (idx, fx) in enumerate(test.iterrows()):
            rows.append(row("recent", inst, rnd, fx, Pr[j], w))
            rows.append(row("per_team", inst, rnd, fx, pt[idx], w))
            rows.append(row("elo", inst, rnd, fx, elo[j], w))
        print(f"  {inst:<22} {rnd:<12} n={len(test):>2} done")

    oof = pd.DataFrame(rows)
    oof.to_csv("exp_ctxsize_oof.csv", index=False)
    print("\n=== context-size sweep: recency-weighted log-loss (181 KO matches) ===")
    print(f"  {'recent(~10k)':<14} {wll(oof[oof.scheme=='recent']):.4f}")
    print(f"  {'per_team(~5k)':<14} {wll(oof[oof.scheme=='per_team']):.4f}")
    print(f"  {'elo':<14} {wll(oof[oof.scheme=='elo']):.4f}")
    print("  --- small local kNN, paired vs per_team (negative = better) ---")
    for k in SIZES:
        s = f"knn{k}"
        m, lo, hi = paired(oof[oof.scheme == s], oof[oof.scheme == "per_team"])
        print(f"  {s:<14} {wll(oof[oof.scheme==s]):.4f}   paired {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
