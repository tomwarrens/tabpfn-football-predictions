"""Post-hoc ensemble of TabPFN(per_team) and Elo, scored on the saved round-by-round OOF.

Two pools of the two forecasts:
  - log-opinion (geometric): p ~ p_pt^a * p_elo^(1-a), renormalized  (sharper, usual choice for log-loss)
  - linear (arithmetic):     p =  a*p_pt + (1-a)*p_elo

The mixing weight `a` is chosen honestly by leave-one-tournament-out: for each held-out
tournament pick the `a` that minimizes recency-weighted log-loss on the *other* tournaments,
apply it to the held-out one, pool. The grid spans a=0 (pure Elo) to a=1 (pure per_team), so
if the mix never helps out-of-sample the honest selection falls back to a pure model.

    uv run python ensemble.py            # uses validation_rounds_oof.csv
"""
import argparse
import numpy as np
import pandas as pd

LABELS = ["home_win", "draw", "away_win"]
PCOLS = ["p_home_win", "p_draw", "p_away_win"]
KEY = ["instance", "round", "home_team", "away_team"]
KO_ORDER = ["R32", "R16", "QF", "SF", "third_place", "final"]


def load_aligned(path, a_scheme, b_scheme):
    oof = pd.read_csv(path)
    for s in (a_scheme, b_scheme):
        if s not in set(oof.scheme):
            raise SystemExit(f"scheme '{s}' not in {path}")
    a = oof[oof.scheme == a_scheme].set_index(KEY).sort_index()
    b = oof[oof.scheme == b_scheme].set_index(KEY).sort_index()
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    norm = lambda d: (lambda P: P / P.sum(1, keepdims=True))(np.clip(d[PCOLS].to_numpy(float), 1e-15, 1))
    A, B = norm(a), norm(b)
    yi = a["outcome"].map(LABELS.index).to_numpy()
    w = a["weight"].to_numpy(float)
    inst = a.index.get_level_values("instance").to_numpy()
    rnd = a.index.get_level_values("round").to_numpy()
    return A, B, yi, w, inst, rnd


def lop(A, B, a):
    P = np.exp(a * np.log(A) + (1 - a) * np.log(B))
    return P / P.sum(1, keepdims=True)


def lin(A, B, a):
    P = a * A + (1 - a) * B
    return P / P.sum(1, keepdims=True)


def pmll(P, yi):
    P = np.clip(P, 1e-15, 1 - 1e-15)
    P = P / P.sum(1, keepdims=True)
    return -np.log(P[np.arange(len(P)), yi])


def wll(P, yi, w):
    return float(np.average(pmll(P, yi), weights=w))


def boot_ll(ll, w, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    s = [np.average(ll[i], weights=w[i]) for i in (rng.integers(0, len(ll), len(ll)) for _ in range(n))]
    return np.percentile(s, 2.5), np.percentile(s, 97.5)


def paired(d, w, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    s = [np.average(d[i], weights=w[i]) for i in (rng.integers(0, len(d), len(d)) for _ in range(n))]
    return float(np.average(d, weights=w)), np.percentile(s, 2.5), np.percentile(s, 97.5)


def global_best(A, B, yi, w, pool, grid):
    vals = [(a, wll(pool(A, B, a), yi, w)) for a in grid]
    return min(vals, key=lambda t: t[1])


def lowcv(A, B, yi, w, inst, pool, grid):
    """Honest leave-one-tournament-out. Returns held-out order, ensemble probs, per-fold a picks."""
    order, ens, picks = [], [], {}
    for hi in np.unique(inst):
        dev, ho = inst != hi, np.where(inst == hi)[0]
        a = min(grid, key=lambda a: wll(pool(A[dev], B[dev], a), yi[dev], w[dev]))
        picks[hi] = a
        ens.append(pool(A[ho], B[ho], a))
        order.append(ho)
    return np.concatenate(order), np.vstack(ens), picks


def run_pool(name, pool, A, B, yi, w, inst, rnd, grid):
    ga, gv = global_best(A, B, yi, w, pool, grid)
    order, ensP, picks = lowcv(A, B, yi, w, inst, pool, grid)
    yo, wo, Ao, Bo, ro = yi[order], w[order], A[order], B[order], rnd[order]
    h = wll(ensP, yo, wo)
    lo, hi = boot_ll(pmll(ensP, yo), wo)
    dE = paired(pmll(ensP, yo) - pmll(Bo, yo), wo)   # vs elo
    dP = paired(pmll(ensP, yo) - pmll(Ao, yo), wo)   # vs per_team
    print(f"\n--- {name} pool ---")
    print(f"  global-best a (in-sample, optimistic): a={ga:.2f}  wll={gv:.4f}")
    print(f"  honest leave-one-tournament-out:       wll={h:.4f}  [{lo:.3f},{hi:.3f}]")
    cnt = pd.Series(list(picks.values())).value_counts().sort_index()
    print(f"  a picks across {len(picks)} folds: {dict(cnt)}")
    print(f"  paired vs elo:      {dE[0]:+.4f}  [{dE[1]:+.4f}, {dE[2]:+.4f}]")
    print(f"  paired vs per_team: {dP[0]:+.4f}  [{dP[1]:+.4f}, {dP[2]:+.4f}]")
    present = [r for r in KO_ORDER if r in set(ro)]
    print("  per-round wll (ens / per_team / elo):")
    for r in present:
        m = ro == r
        print(f"    {r:<12} {wll(ensP[m], yo[m], wo[m]):.3f} / "
              f"{wll(Ao[m], yo[m], wo[m]):.3f} / {wll(Bo[m], yo[m], wo[m]):.3f}   (n={int(m.sum())})")
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default="validation_rounds_oof.csv")
    ap.add_argument("--a", default="per_team")
    ap.add_argument("--b", default="elo")
    args = ap.parse_args()

    A, B, yi, w, inst, rnd = load_aligned(args.oof, args.a, args.b)
    grid = np.round(np.linspace(0, 1, 21), 2)
    print(f"{len(yi)} matches across {len(np.unique(inst))} tournaments; "
          f"a=1 -> pure {args.a}, a=0 -> pure {args.b}")
    print(f"\nstandalone (recency-weighted): {args.a} {wll(A, yi, w):.4f}   {args.b} {wll(B, yi, w):.4f}")
    run_pool("log-opinion", lop, A, B, yi, w, inst, rnd, grid)
    run_pool("linear", lin, A, B, yi, w, inst, rnd, grid)


if __name__ == "__main__":
    main()
