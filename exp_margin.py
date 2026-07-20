"""Experiment A: does the goal MARGIN, used as a richer TabPFN target and then marginalized
back to home/draw/away, beat the plain 3-class result target on the 3-way log-loss?

Same production config (per_team context + recent-h2h features, n_estimators=8) and the same
recency-weighted knockout harness as exp_h2h.py, so the only thing that changes is the target:

  result3  -> classes {home_win, draw, away_win}                          (production baseline)
  margin5  -> classes {A2, A1, D, H1, H2}   (away/home by 2+, by 1, draw)  summed back to 3-way
  margin7  -> classes {A3, A2, A1, D, H1, H2, H3}                          summed back to 3-way

Margin classes are capped (e.g. H2 = home win by 2 or more). After predict_proba we sum each
bucket's mass into its parent result, floor at 1e-4 and renormalize (mirrors production
clip_normalize, so a context that never saw, say, an away win pays for it honestly).

    uv run python exp_margin.py
"""
import numpy as np
import pandas as pd

from context import per_team
from features_h2h import RECENT_H2H_FEATURES, add_recent_h2h
from predict import FEATURES, MAX_TRAIN
from rounds import infer_rounds
from validate import fit_tabpfn, load_feats, to_canonical
from validate_rounds import PCOLS, decay_weight, ko_folds, per_match_ll

HALF_LIFE, START_YEAR = 8.0, 2002
COLS = list(FEATURES) + RECENT_H2H_FEATURES
LABELS = ["home_win", "draw", "away_win"]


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
    """In how many tournament instances does scheme a beat scheme b (lower weighted log-loss)?"""
    wins = tot = 0
    for inst in oof["instance"].unique():
        da = oof[(oof.scheme == a) & (oof.instance == inst)]
        db = oof[(oof.scheme == b) & (oof.instance == inst)]
        if not len(da):
            continue
        tot += 1
        wins += wll(da) < wll(db)
    return wins, tot


def floor3(P):
    P = np.clip(np.asarray(P, float), 1e-4, 1.0)
    return P / P.sum(1, keepdims=True)


def bucketizer(cap):
    """Return (label_fn, parent_map) for a symmetric margin scheme capped at +/-cap.
    cap=2 -> 5 classes, cap=3 -> 7 classes."""
    def lab(gd):
        g = int(np.clip(gd, -cap, cap))
        return "D" if g == 0 else (f"H{g}" if g > 0 else f"A{-g}")
    parent = {}
    for g in range(-cap, cap + 1):
        parent[lab(g)] = "home_win" if g > 0 else ("away_win" if g < 0 else "draw")
    return lab, parent


def to_3way(proba, classes, parent):
    P = np.zeros((len(proba), 3))
    for ci, c in enumerate(classes):
        P[:, LABELS.index(parent[c])] += proba[:, ci]
    return floor3(P)


def fit_fold(train, test):
    """One fit per (per_team context group) x scheme; contexts identical across schemes."""
    groups = {}
    for idx, fx in test.iterrows():
        _, sig = per_team(train, fx, MAX_TRAIN)
        groups.setdefault(sig, []).append(idx)

    schemes = {"result3": None, "margin5": bucketizer(2), "margin7": bucketizer(3)}
    preds = {name: {} for name in schemes}
    for idxs in groups.values():
        ctx, _ = per_team(train, test.loc[idxs[0]], MAX_TRAIN)
        Xtest = test.loc[idxs][COLS].values
        gd = (ctx["home_score"] - ctx["away_score"]).to_numpy(float)
        for name, scheme in schemes.items():
            if scheme is None:
                clf = fit_tabpfn(ctx, features=COLS, n_estimators=8)
                P = floor3(to_canonical(clf.predict_proba(Xtest), clf.classes_))
            else:
                lab, parent = scheme
                ctx2 = ctx.assign(outcome=[lab(g) for g in gd])
                clf = fit_tabpfn(ctx2, features=COLS, n_estimators=8)
                P = to_3way(clf.predict_proba(Xtest), clf.classes_, parent)
            for j, idx in enumerate(idxs):
                preds[name][idx] = P[j]
    return preds


def main():
    feats = add_recent_h2h(load_feats(False))
    feats["round"] = infer_rounds(feats)
    played = feats[feats["outcome"].notna()].copy()

    rows = []
    for inst, year, rnd, train, test in ko_folds(played, START_YEAR):
        w = decay_weight(year, HALF_LIFE)
        preds = fit_fold(train, test)
        for idx, fx in test.iterrows():
            base = {"instance": inst, "round": rnd, "home_team": fx["home_team"],
                    "away_team": fx["away_team"], "outcome": fx["outcome"], "weight": w}
            for name in preds:
                rows.append({**base, "scheme": name, **dict(zip(PCOLS, preds[name][idx]))})
        print(f"  {inst:<22} {rnd:<12} n={len(test):>2} done", flush=True)

    oof = pd.DataFrame(rows)
    oof.to_csv("exp_margin_oof.csv", index=False)
    print("\n=== margin-as-target vs 3-class result (181 KO matches, per_team + h2h) ===")
    for s in ["result3", "margin5", "margin7"]:
        print(f"  {s:<10} {wll(oof[oof.scheme == s]):.4f}")
    print("  --- paired vs result3 (negative = margin helps) ---")
    for s in ["margin5", "margin7"]:
        m, lo, hi = paired(oof[oof.scheme == s], oof[oof.scheme == "result3"])
        w, t = inst_wins(oof, s, "result3")
        print(f"  {s:<10} paired {m:+.4f} [{lo:+.4f}, {hi:+.4f}]   beats baseline in {w}/{t} tournaments")


if __name__ == "__main__":
    main()
