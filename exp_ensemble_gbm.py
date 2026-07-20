"""Ensemble TabPFN with other model families (CatBoost, LightGBM), compliant since TabPFN
stays in the pipeline. The two prior ensembles (per_team+Elo, bagged-context) were null because
their members were correlated strength models; a same-feature GBM is another strength model, so
the open question is whether a *different model family* decorrelates the errors enough to help.

Members (all on production MODEL_FEATURES = FEATURES + recent-h2h):
  tab_pt   TabPFN, per_team context per fixture (production baseline)
  tab_full TabPFN, full recency pool (isolates context effect from family effect)
  cat      CatBoost, full pool, recency-decayed sample weights
  lgb      LightGBM, full pool, recency-decayed sample weights
Ensembles: equal-weight linear + log pools of tab_pt with {cat},{lgb},{cat,lgb},{tab_full,cat,lgb}.

The result is explained by the error-correlation block: per-match log-loss correlation between
tab_pt and each other member. High correlation => pooling cannot decorrelate => null is mechanistic.
Recency-weighted, paired per-match, leave-one-tournament-out wins, on the 181-match KO harness.

    uv run python exp_ensemble_gbm.py
"""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

from context import per_team
from features_h2h import add_recent_h2h
from predict import MAX_TRAIN, MODEL_FEATURES
from rounds import infer_rounds
from validate import fit_tabpfn, load_feats, to_canonical
from validate_rounds import PCOLS, decay_weight, ko_folds, per_match_ll

HALF_LIFE, START_YEAR = 8.0, 2002
COLS = list(MODEL_FEATURES)
FLOOR = 1e-4
MEMBERS = ["tab_pt", "tab_full", "cat", "lgb"]


def cat_clf():
    return CatBoostClassifier(iterations=400, depth=5, learning_rate=0.05, l2_leaf_reg=3.0,
                              loss_function="MultiClass", random_seed=42, verbose=False,
                              allow_writing_files=False)


def lgb_clf():
    return LGBMClassifier(n_estimators=400, num_leaves=31, learning_rate=0.05, min_child_samples=30,
                          subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=42,
                          n_jobs=-1, verbose=-1)


def lin(ps):
    p = np.mean(ps, axis=0)
    return p / p.sum()


def logpool(ps):
    L = np.mean([np.log(np.clip(p, FLOOR, 1.0)) for p in ps], axis=0)
    e = np.exp(L)
    return e / e.sum()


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


def preds_pt(train, test):
    """TabPFN per_team context, one fit per distinct fixture signature. {idx: proba}."""
    groups = {}
    for idx, fx in test.iterrows():
        _, sig = per_team(train, fx, MAX_TRAIN)
        groups.setdefault(sig, []).append(idx)
    out = {}
    for idxs in groups.values():
        ctx, _ = per_team(train, test.loc[idxs[0]], MAX_TRAIN)
        clf = fit_tabpfn(ctx, features=COLS, n_estimators=8)
        P = to_canonical(clf.predict_proba(test.loc[idxs][COLS].values), clf.classes_)
        for j, idx in enumerate(idxs):
            out[idx] = P[j]
    return out


def preds_pool(pool, test, clf, sw=None):
    """Fit any sklearn-style clf on the whole pool, predict the round. {idx: proba}.
    Labels coerced to a plain object array (CatBoost rejects pandas StringArray)."""
    y = np.asarray(pool["outcome"], dtype=object)
    clf.fit(pool[COLS].values, y, sample_weight=sw)
    P = to_canonical(clf.predict_proba(test[COLS].values), clf.classes_)
    return {idx: P[j] for j, idx in enumerate(test.index)}


def corr_block(oof):
    """Pearson correlation of per-match log-loss between members (aligned on common matches)."""
    key = ["instance", "round", "home_team", "away_team"]
    frames = {m: oof[oof.scheme == m].set_index(key).sort_index() for m in MEMBERS}
    idx = None
    for m in MEMBERS:
        idx = frames[m].index if idx is None else idx.intersection(frames[m].index)
    ll = {m: per_match_ll(frames[m].loc[idx]) for m in MEMBERS}
    print("\n=== per-match log-loss correlation (lower = errors more decorrelated) ===")
    print(f"  {'':<9}" + "".join(f"{m:>9}" for m in MEMBERS))
    for a in MEMBERS:
        print(f"  {a:<9}" + "".join(f"{np.corrcoef(ll[a], ll[b])[0, 1]:>9.2f}" for b in MEMBERS))


def main():
    feats = add_recent_h2h(load_feats(False))
    feats["round"] = infer_rounds(feats)
    played = feats[feats["outcome"].notna()].copy()

    rows = []
    for inst, year, rnd, train, test in ko_folds(played, START_YEAR):
        w = decay_weight(year, HALF_LIFE)
        pool = train.tail(MAX_TRAIN)
        sw = np.array([decay_weight(y, HALF_LIFE) for y in pool["date"].dt.year])

        # fit_tabpfn already returns a fitted clf, so predict tab_full directly
        tf = fit_tabpfn(pool, features=COLS, n_estimators=8)
        Pf = to_canonical(tf.predict_proba(test[COLS].values), tf.classes_)
        m = {
            "tab_pt": preds_pt(train, test),
            "tab_full": {idx: Pf[j] for j, idx in enumerate(test.index)},
            "cat": preds_pool(pool, test, cat_clf(), sw),
            "lgb": preds_pool(pool, test, lgb_clf(), sw),
        }

        for idx, fx in test.iterrows():
            pt, tf_, ca, lg = m["tab_pt"][idx], m["tab_full"][idx], m["cat"][idx], m["lgb"][idx]
            preds = {
                "tab_pt": pt, "tab_full": tf_, "cat": ca, "lgb": lg,
                "tc_lin": lin([pt, ca]), "tc_log": logpool([pt, ca]),
                "tl_lin": lin([pt, lg]), "tl_log": logpool([pt, lg]),
                "tcl_lin": lin([pt, ca, lg]), "tcl_log": logpool([pt, ca, lg]),
                "all_lin": lin([pt, tf_, ca, lg]), "all_log": logpool([pt, tf_, ca, lg]),
            }
            base = {"instance": inst, "round": rnd, "home_team": fx["home_team"],
                    "away_team": fx["away_team"], "outcome": fx["outcome"], "weight": w}
            for name, p in preds.items():
                rows.append({**base, "scheme": name, **dict(zip(PCOLS, p))})
        print(f"  {inst:<22} {rnd:<12} n={len(test):>2} done", flush=True)

    oof = pd.DataFrame(rows)
    oof.to_csv("exp_ensemble_gbm_oof.csv", index=False)

    print("\n=== standalone members (181 KO matches) ===")
    for s in MEMBERS:
        print(f"  {s:<9} {wll(oof[oof.scheme == s]):.4f}")
    corr_block(oof)

    print("\n=== ensembles vs tab_pt (negative paired = ensemble beats production) ===")
    for s in ("tc_lin", "tc_log", "tl_lin", "tl_log", "tcl_lin", "tcl_log", "all_lin", "all_log"):
        val = wll(oof[oof.scheme == s])
        mu, lo, hi = paired(oof[oof.scheme == s], oof[oof.scheme == "tab_pt"])
        wn, t = inst_wins(oof, s, "tab_pt")
        print(f"  {s:<8} {val:.4f}   vs tab_pt {mu:+.4f} [{lo:+.4f}, {hi:+.4f}]  beats {wn}/{t}")


if __name__ == "__main__":
    main()
