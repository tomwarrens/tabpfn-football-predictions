"""Rest / fatigue features, orthogonal-to-strength like travel: how fresh each side is going into
the fixture, versus how much it was made to grind in the rounds before.

Three blocks, all leakage-safe (a match sees only that team's strictly earlier matches):
  - rest days      : days since each team's most recent prior match (home, away, home-minus-away)
  - previous-round : did the team's most recent prior match go past 90 minutes (extra time or a
                     shootout)?  1/0 for home and away, plus the diff.  Read from ninety.py's
                     `went_to_et` (penalty + verified/clear ET goal), so it needs no extra fetch.
  - minutes so far : cumulative minutes played in *this* tournament before the fixture, counting a
                     game that reached extra time as 120 and a regulation game as 90 (home, away,
                     diff).  Resets each tournament.

Sign convention matches the other *_diff features: diff = home_value - away_value.  A positive
rest_diff means the home side is the fresher one; a positive prev_et_diff / cum_min_diff means the
home side carried the heavier extra-time / minutes load.

Teams with no prior match (a nation's first-ever game) get NaN rest/prev_et; TabPFN v3 handles
missing values natively.  For knockout fixtures the previous match is always the group stage or an
earlier round, so the scored set is fully covered.

    from features_rest import add_rest, REST_FEATURES, REST_LITE
"""
import numpy as np
import pandas as pd

from ninety import ninety_table

REST_FEATURES = ["home_rest_days", "away_rest_days", "rest_diff",
                 "home_prev_et", "away_prev_et", "prev_et_diff",
                 "home_cum_min", "away_cum_min", "cum_min_diff"]
# the three home-vs-away asymmetries only (parsimonious variant)
REST_LITE = ["rest_diff", "prev_et_diff", "cum_min_diff"]

# feature blocks, so an experiment can test each in isolation
REST_DAYS = ["home_rest_days", "away_rest_days", "rest_diff"]
REST_PREVET = ["home_prev_et", "away_prev_et", "prev_et_diff"]
REST_CUMMIN = ["home_cum_min", "away_cum_min", "cum_min_diff"]


def _went_long_lookup():
    """(date, home, away) -> True if the game reached extra time or penalties (90-min draw)."""
    tab = ninety_table()
    return {(t.date, t.home_team, t.away_team): bool(t.went_to_et) for t in tab.itertuples()}


def add_rest(df):
    """Attach the rest/fatigue features. `df` needs date / home_team / away_team / tournament."""
    out = df.copy()
    d = out["date"]
    if not np.issubdtype(d.dtype, np.datetime64):
        d = pd.to_datetime(d)
    ds = d.dt.strftime("%Y-%m-%d")

    wl = _went_long_lookup()
    went = np.array([wl.get(k, False) for k in zip(ds, out["home_team"], out["away_team"])])
    match_min = np.where(went, 120.0, 90.0)                     # minutes played in the match (proxy)
    inst = out["tournament"].astype(str) + "|" + d.dt.year.astype(str)   # reset cum minutes per tournament

    idx = out.index.to_numpy()
    n = len(out)
    long = pd.DataFrame({
        "mid": np.concatenate([idx, idx]),
        "side": np.array(["home"] * n + ["away"] * n),
        "team": np.concatenate([out["home_team"].to_numpy(), out["away_team"].to_numpy()]),
        "date": np.concatenate([d.to_numpy(), d.to_numpy()]),
        "inst": np.concatenate([inst.to_numpy(), inst.to_numpy()]),
        "went": np.concatenate([went, went]),
        "mmin": np.concatenate([match_min, match_min]),
    }).sort_values(["team", "date"], kind="mergesort")

    g = long.groupby("team", sort=False)
    long["rest_days"] = (long["date"] - g["date"].shift(1)) / np.timedelta64(1, "D")
    long["prev_et"] = g["went"].shift(1).astype("float")       # NaN before a team's first match
    gi = long.groupby(["team", "inst"], sort=False)
    long["cum_min"] = gi["mmin"].cumsum() - long["mmin"]       # minutes strictly before this match

    home = long[long.side == "home"].set_index("mid")
    away = long[long.side == "away"].set_index("mid")
    for base, src in [("rest_days", "rest_days"), ("prev_et", "prev_et"), ("cum_min", "cum_min")]:
        out[f"home_{base}"] = home[src].reindex(idx).to_numpy()
        out[f"away_{base}"] = away[src].reindex(idx).to_numpy()
    out["rest_diff"] = out["home_rest_days"] - out["away_rest_days"]
    out["prev_et_diff"] = out["home_prev_et"] - out["away_prev_et"]
    out["cum_min_diff"] = out["home_cum_min"] - out["away_cum_min"]
    return out


if __name__ == "__main__":  # coverage + sanity on KO matches
    from rounds import KO_ROUNDS, infer_rounds
    from validate import load_feats
    feats = add_rest(load_feats(False))
    feats["round"] = infer_rounds(feats)
    ko = feats[feats["round"].isin(KO_ROUNDS) & (feats["date"].dt.year >= 2002)]
    print("KO-match coverage (rest_days / cum_min should be ~1.0; prev_et ~1.0):")
    print(ko[REST_FEATURES].notna().mean().round(3).to_string())
    print("\nprev_et rate on KO matches (share arriving off an ET/pens game):")
    print(f"  home {ko['home_prev_et'].mean():.3f}   away {ko['away_prev_et'].mean():.3f}")
    print(f"rest_diff spread: median |rest_diff| = {ko['rest_diff'].abs().median():.1f} days, "
          f"share with |diff|>=1: {(ko['rest_diff'].abs() >= 1).mean():.2f}")
    cur = ko[ko["date"].dt.year == 2026][["round", "home_team", "away_team",
            "home_rest_days", "away_rest_days", "home_prev_et", "away_prev_et",
            "home_cum_min", "away_cum_min"]]
    print(f"\n2026 KO sample ({len(cur)} rows):")
    print(cur.to_string(index=False))
