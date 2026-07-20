"""Round-by-round, recency-weighted, per-game-context validation (eval-only).

Mirrors how the competition scores us: predict each World Cup knockout round on its own,
knowing that tournament's earlier rounds, on past World Cups. Weights recent tournaments
more (cutoff + exponential decay). Sweeps several per-fixture context schemes and selects
honestly via leave-one-WC-out. All metrics are computed post-hoc from a stored OOF table.

    uv run python validate.py            # build the feature cache first
    uv run python validate_rounds.py --schemes recent,data_richness,per_team,similarity
"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd

import context as ctxmod
from features_tourn import add_tournament_state, TOURN_FEATURES
from predict import FEATURES, MAX_TRAIN
from rounds import CLEAN_WC_YEARS, KO_ROUNDS, infer_rounds
from validate import (b_base_rate, b_elo, b_uniform, fit_tabpfn, load_feats, to_canonical)

TARGET_YEAR = 2026
LABELS = ["home_win", "draw", "away_win"]
PCOLS = ["p_home_win", "p_draw", "p_away_win"]
BASELINES = ["uniform", "base_rate", "elo"]


# --------------------------------------------------------------------- metrics
def per_match_ll(df):
    P = np.clip(df[PCOLS].to_numpy(float), 1e-15, 1 - 1e-15)
    P = P / P.sum(1, keepdims=True)
    yi = df["outcome"].map(LABELS.index).to_numpy()
    return -np.log(P[np.arange(len(df)), yi])


def wll(df):
    """Recency-weighted average log-loss over an OOF subframe."""
    if len(df) == 0:
        return float("nan")
    return float(np.average(per_match_ll(df), weights=df["weight"].to_numpy()))


def boot_ci(df, n=2000, seed=0):
    ll, w = per_match_ll(df), df["weight"].to_numpy()
    rng = np.random.default_rng(seed)
    s = [np.average(ll[i], weights=w[i]) for i in (rng.integers(0, len(ll), len(ll)) for _ in range(n))]
    return np.percentile(s, 2.5), np.percentile(s, 97.5)


def paired_delta(oof, scheme, base="recent", n=2000, seed=0):
    """Per-match weighted mean log-loss difference scheme - base (negative = scheme better)."""
    key = ["instance", "round", "home_team", "away_team"]
    a = oof[oof.scheme == scheme].set_index(key).sort_index()
    b = oof[oof.scheme == base].set_index(key).sort_index()
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    diff = per_match_ll(a) - per_match_ll(b)
    w = a["weight"].to_numpy()
    rng = np.random.default_rng(seed)
    s = [np.average(diff[i], weights=w[i]) for i in (rng.integers(0, len(diff), len(diff)) for _ in range(n))]
    return np.average(diff, weights=w), np.percentile(s, 2.5), np.percentile(s, 97.5)


def lowcv_autoselect(oof, schemes):
    """Leave-one-tournament-out: pick the best scheme on the other tournaments, apply to the
    held-out one. Returns the pooled held-out OOF and the per-instance picks."""
    held, picks = [], {}
    for hi in sorted(oof["instance"].unique()):
        dev = oof[(oof.scheme.isin(schemes)) & (oof.instance != hi)]
        best = min(schemes, key=lambda s: wll(dev[dev.scheme == s]))
        picks[hi] = best
        held.append(oof[(oof.instance == hi) & (oof.scheme == best)])
    return pd.concat(held), picks


# ----------------------------------------------------------------------- folds
def decay_weight(year, half_life):
    return 0.5 ** ((TARGET_YEAR - year) / half_life)


def ko_folds(played, start_year):
    """List of (instance, year, round, train, test) for each knockout round of a registered
    tournament (World Cup / Euro / Copa) at or after start_year."""
    folds = []
    ko = played[played["round"].isin(KO_ROUNDS)]
    for (tournament, year), grp in ko.groupby([ko["tournament"], ko["date"].dt.year]):
        if year < start_year:
            continue
        for rnd in KO_ROUNDS:
            test = grp[grp["round"] == rnd]
            if len(test):
                train = played[played["date"] < test["date"].min()]
                folds.append((f"{tournament} {year}", int(year), rnd, train, test))
    return folds


def _row(scheme, inst, rnd, fx, p, w):
    return {"scheme": scheme, "instance": inst, "round": rnd, "date": fx["date"],
            "home_team": fx["home_team"], "away_team": fx["away_team"],
            "outcome": fx["outcome"], "p_home_win": p[0], "p_draw": p[1],
            "p_away_win": p[2], "weight": w}


# ---------------------------------------------------------------------- report
def report(oof, schemes, args):
    rounds_present = [r for r in KO_ROUNDS if r in set(oof["round"])]
    print(f"\n=== weighted log-loss (cutoff>={args.start_year}, half-life {args.half_life}y) ===")
    header = f"{'method':<14}{'pooled':>8}{'  95% CI':>16}   " + "".join(f"{r:>12}" for r in rounds_present)
    print(header)
    for s in schemes + BASELINES:
        sub = oof[oof.scheme == s]
        lo, hi = boot_ci(sub)
        per_round = "".join(f"{wll(sub[sub['round'] == r]):>12.3f}" for r in rounds_present)
        print(f"{s:<14}{wll(sub):>8.3f}   [{lo:.3f},{hi:.3f}]   {per_round}")

    pooled, picks = lowcv_autoselect(oof, schemes)
    print(f"\n=== leave-one-tournament-out auto-select (context schemes only) ===")
    print(f"  pooled weighted log-loss {wll(pooled):.4f}   picks: {dict(Counter(picks.values()))}")

    print(f"\n=== paired vs 'recent' (negative = better; weighted mean delta log-loss) ===")
    for s in [x for x in schemes if x != "recent"]:
        m, lo, hi = paired_delta(oof, s)
        print(f"  {s:<14} {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]")

    n_matches = oof[oof.scheme == schemes[0]].shape[0]
    n_inst = oof["instance"].nunique()
    print(f"\nsmall-N note: {n_matches} KO matches across {n_inst} tournaments; "
          f"treat differences inside the CIs as noise. R32 has no pre-2026 data.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schemes", default="recent,data_richness,per_team,similarity")
    ap.add_argument("--start-year", type=int, default=2002)
    ap.add_argument("--half-life", type=float, default=8.0)
    ap.add_argument("--max-train", type=int, default=MAX_TRAIN)
    ap.add_argument("--n-estimators", type=int, default=8)
    ap.add_argument("--model-path", default=None,
                    help="TabPFN checkpoint; a bare filename resolves from the tabpfn cache dir "
                         "(e.g. tabpfn-v2.5-classifier-v2.5_default.ckpt). Default uses the "
                         "package default (v3).")
    ap.add_argument("--knn-k", type=int, default=ctxmod.KNN_K)
    ap.add_argument("--with-tourn", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--out", default="validation_rounds_oof.csv")
    args = ap.parse_args()

    feats = load_feats(args.refresh)
    if args.with_tourn:
        feats = add_tournament_state(feats)
    feats["round"] = infer_rounds(feats)
    feat_cols = list(FEATURES) + (TOURN_FEATURES if args.with_tourn else [])
    played = feats[feats["outcome"].notna()].copy()

    folds = ko_folds(played, args.start_year)
    schemes = args.schemes.split(",")
    print(f"{len(folds)} knockout folds across {len({i for i, *_ in folds})} tournaments; "
          f"schemes: {schemes}")

    rows = []
    for inst, year, rnd, train, test in folds:
        w = decay_weight(year, args.half_life)
        pool_recent = train.tail(args.max_train)
        base = {"uniform": b_uniform(len(test)),
                "base_rate": b_base_rate(pool_recent["outcome"].values, len(test)),
                "elo": b_elo(pool_recent, test)}
        for name, P in base.items():
            for j, (_, fx) in enumerate(test.iterrows()):
                rows.append(_row(name, inst, rnd, fx, P[j], w))

        for s in schemes:
            sel = ctxmod.SELECTORS[s]
            ctxs, groups = {}, {}
            for idx, fx in test.iterrows():
                ctx, sig = sel(train, fx, args.max_train, knn_k=args.knn_k)
                ctxs.setdefault(sig, ctx)
                groups.setdefault(sig, []).append(idx)
            for sig, idxs in groups.items():
                clf = fit_tabpfn(ctxs[sig], features=feat_cols, n_estimators=args.n_estimators,
                                 **({"model_path": args.model_path} if args.model_path else {}))
                sub = test.loc[idxs]
                P = to_canonical(clf.predict_proba(sub[feat_cols].values), clf.classes_)
                for j, idx in enumerate(idxs):
                    rows.append(_row(s, inst, rnd, test.loc[idx], P[j], w))
        print(f"  {inst:<22} {rnd:<12} n={len(test):>2} done")

    oof = pd.DataFrame(rows)
    oof.to_csv(args.out, index=False)
    print(f"\nOOF -> {args.out}")
    report(oof, schemes, args)


if __name__ == "__main__":
    main()
