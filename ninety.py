"""Reconstruct the 90-minute result from martj42 goalscorers.csv + shootouts.csv.

The competition scores the 90-minute outcome: any knockout tie that reached extra time is a draw
at 90 even if an ET goal or a shootout later decided it. results.csv stores the full-time
(ET-inclusive) score, so for those games the stored outcome is a win/loss the competition would
score as a draw. This module derives, per game, the 90-minute score and outcome, and flags the
cases that cannot be settled from goal minutes alone.

Minute convention (verified against this data): the running clock is used and second-half
stoppage is *usually* logged as 90 but sometimes as 91-99, so:
  - goals with minute <= 90            -> counted in the 90-minute score
  - goals with minute >= 100           -> unambiguous extra time
  - goals with minute in 91..99        -> ambiguous (regulation stoppage vs early ET); flagged
A knockout game reached extra time iff it was level at 90. We detect that via shootouts.csv
membership (penalties, already stored level) or an ET goal; the ambiguous band is never
auto-resolved, it is surfaced for ground-truth review.
"""
import os

import numpy as np
import pandas as pd

GS, SO, RES = "goalscorers.csv", "shootouts.csv", "results.csv"
_BASE = "https://raw.githubusercontent.com/martj42/international_results/master"
GS_URL, SO_URL = f"{_BASE}/goalscorers.csv", f"{_BASE}/shootouts.csv"
ET_CLEAR = 100          # minute >= this is unambiguously extra time
AMBIG_LO, AMBIG_HI = 91, 99


def _ensure(path, url):
    """Download a martj42 file to the repo if it is not already cached (keeps predict.py
    reproducible without a committed copy)."""
    if not os.path.exists(path):
        pd.read_csv(url).to_csv(path, index=False)

# The eight golden-goal-era knockout games whose deciding goal fell in the ambiguous 91-99
# running-clock band (regulation stoppage vs early extra time). Resolved by a 23-agent
# ground-truth audit cross-checked against goal minutes, with 2005 Germany-Mexico confirmed via
# FIFA/ESPN match reports (3-3 in regulation, Ballack's 97' in extra time). All eight reached
# extra time, so all are 90-minute draws.
AMBIGUOUS_ET = {
    ("1997-12-19", "Uruguay", "Australia"),
    ("1999-08-01", "Mexico", "United States"),
    ("2002-06-22", "Senegal", "Turkey"),
    ("2003-06-29", "France", "Cameroon"),
    ("2005-06-29", "Germany", "Mexico"),
    ("2006-06-24", "Argentina", "Mexico"),
    ("2010-06-26", "United States", "Ghana"),
    ("2024-06-30", "England", "Slovakia"),
}


def _skey(df):
    return list(zip(df["date"].astype(str), df["home_team"], df["away_team"]))


def ninety_table():
    """Per-game 90-minute reconstruction keyed by (date, home_team, away_team)."""
    _ensure(GS, GS_URL)
    _ensure(SO, SO_URL)
    r = pd.read_csv(RES)
    r["date"] = pd.to_datetime(r["date"]).dt.strftime("%Y-%m-%d")
    r = r.dropna(subset=["home_score"]).copy()
    r["home_score"] = r["home_score"].astype(int)
    r["away_score"] = r["away_score"].astype(int)

    g = pd.read_csv(GS)
    g["date"] = pd.to_datetime(g["date"]).dt.strftime("%Y-%m-%d")
    g["minute"] = pd.to_numeric(g["minute"], errors="coerce")

    so = pd.read_csv(SO)
    so["date"] = pd.to_datetime(so["date"]).dt.strftime("%Y-%m-%d")
    pen_keys = set(_skey(so))

    K = ["date", "home_team", "away_team"]

    def count(mask, side_team_col):
        sub = g[mask]
        home = sub[sub["team"] == sub["home_team"]].groupby(K).size()
        away = sub[sub["team"] == sub["away_team"]].groupby(K).size()
        return home, away

    gh_all, ga_all = count(g["minute"].notna() | g["minute"].isna(), None)   # every recorded goal
    gh_90, ga_90 = count(g["minute"] <= 90, None)
    gh_et, ga_et = count(g["minute"] >= ET_CLEAR, None)
    amb = g[g["minute"].between(AMBIG_LO, AMBIG_HI)].groupby(K).size()
    nan_min = g[g["minute"].isna()].groupby(K).size()

    rows = []
    for _, row in r.iterrows():
        k = (row["date"], row["home_team"], row["away_team"])
        ft_h, ft_a = int(row["home_score"]), int(row["away_score"])
        a_h, a_a = int(gh_all.get(k, 0)), int(ga_all.get(k, 0))
        n90_h, n90_a = int(gh_90.get(k, 0)), int(ga_90.get(k, 0))
        n_et = int(gh_et.get(k, 0)) + int(ga_et.get(k, 0))
        n_amb = int(amb.get(k, 0))
        n_nan = int(nan_min.get(k, 0))
        # coverage: recorded goals reconcile to the stored full-time score, none with a lost minute
        covered = (a_h == ft_h) and (a_a == ft_a) and (n_nan == 0)
        is_pen = k in pen_keys
        ft_dec = ft_h != ft_a
        level90 = (n90_h == n90_a)

        et_kind, ambiguous = "none", False
        if is_pen:
            et_kind = "penalty"                       # already stored level; 90-min = draw
        elif k in AMBIGUOUS_ET:
            et_kind = "et_goal_verified"              # 91-99 winner confirmed as extra time (audit)
        elif covered and n_et > 0:
            et_kind = "et_goal_clear"                 # >=100' goal => reached ET => level at 90
        elif covered and ft_dec and level90 and n_amb > 0:
            et_kind, ambiguous = "ambiguous_91_99", True   # golden-goal vs regulation stoppage
        elif not covered:
            et_kind = "uncovered"

        went_to_et = et_kind in ("penalty", "et_goal_clear", "et_goal_verified")
        if went_to_et:
            out90 = "draw"
        elif covered and not ambiguous:
            out90 = ("home_win" if n90_h > n90_a else "away_win" if n90_h < n90_a else "draw")
        else:
            out90 = np.nan                            # ambiguous or uncovered: not auto-decided

        out_ft = ("home_win" if ft_h > ft_a else "away_win" if ft_h < ft_a else "draw")
        rows.append({**dict(zip(K, k)), "ft_h": ft_h, "ft_a": ft_a, "outcome_ft": out_ft,
                     "score90_h": n90_h, "score90_a": n90_a, "outcome90": out90,
                     "covered": covered, "n_amb_9199": n_amb, "n_nan_min": n_nan,
                     "n_et_goal": n_et, "is_pen": is_pen, "et_kind": et_kind,
                     "ambiguous": ambiguous, "went_to_et": went_to_et,
                     "flips": bool(out90 == "draw" and out_ft != "draw")})
    return pd.DataFrame(rows)


def relabel_90min(feats):
    """Override the `outcome` column with the reconstructed 90-minute outcome wherever it can be
    reconstructed (extra-time knockouts become draws); everything else is left unchanged. Only the
    label moves, the features (Elo/form, still ET-based) are untouched. Preserves the index; touches
    played games only. `feats` needs date / home_team / away_team / outcome columns.

    Shipped into predict.py so the in-context training pool learns the 90-minute label the
    competition scores (validated in exp_relabel.py: -0.0040 [-0.0085, +0.0007] on the honest
    knockout backtest, correct and defensive on the extra-time draw misses)."""
    tab = ninety_table()
    lut = {(t.date, t.home_team, t.away_team): t.outcome90
           for t in tab.itertuples() if isinstance(t.outcome90, str)}
    out = feats.copy()
    ds = out["date"].dt.strftime("%Y-%m-%d")
    o90 = pd.Series([lut.get(k) for k in zip(ds, out["home_team"], out["away_team"])],
                    index=out.index)
    mask = o90.notna() & out["outcome"].notna()
    out.loc[mask, "outcome"] = o90[mask]
    return out


if __name__ == "__main__":
    from predict import load_data
    from rounds import KO_ROUNDS, infer_rounds

    df = load_data()
    df["round"] = infer_rounds(df)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    ko = df[df["round"].isin(KO_ROUNDS) & df["home_score"].notna()].copy()

    tab = ninety_table()
    m = ko.merge(tab, on=["date", "home_team", "away_team"], how="left", suffixes=("", "_t"))
    m["year"] = pd.to_datetime(m["date"]).dt.year

    hist = m[m["year"] < 2026]
    print(f"=== KO games in backtest tournaments (pre-2026): {len(hist)} ===")
    print(f"coverage (goals reconcile to FT, no lost minutes): "
          f"{hist['covered'].sum()}/{len(hist)} ({hist['covered'].mean():.1%})")
    print("\net_kind breakdown:")
    print(hist["et_kind"].value_counts().to_string())
    print(f"\nflips (FT win/loss -> 90-min draw): {int(hist['flips'].sum())}")
    print(f"ambiguous (need ground-truth): {int(hist['ambiguous'].sum())}")
    print(f"uncovered KO games: {int((hist['et_kind']=='uncovered').sum())}")

    print("\n--- flips (relabel FT decisive -> 90-min draw) ---")
    cols = ["date", "home_team", "away_team", "round", "ft_h", "ft_a", "et_kind", "n_et_goal"]
    print(hist[hist["flips"]][cols].to_string(index=False))

    print("\n--- ambiguous 91-99 (golden-goal vs regulation stoppage) ---")
    ac = ["date", "home_team", "away_team", "round", "ft_h", "ft_a", "score90_h", "score90_a", "n_amb_9199"]
    amb = hist[hist["ambiguous"]]
    print(amb[ac].to_string(index=False) if len(amb) else "  (none)")

    print("\n--- uncovered KO games (goalscorer data incomplete) ---")
    unc = hist[hist["et_kind"] == "uncovered"]
    print(unc[["date", "home_team", "away_team", "round", "ft_h", "ft_a", "n_nan_min"]].to_string(index=False)
          if len(unc) else "  (none)")

    print("\n--- 2026 KO games (handled manually in results.csv; goalscorers not yet in source) ---")
    cur = m[m["year"] == 2026]
    print(cur[["date", "home_team", "away_team", "round", "ft_h", "ft_a", "covered", "et_kind"]].to_string(index=False)
          if len(cur) else "  (none yet)")
