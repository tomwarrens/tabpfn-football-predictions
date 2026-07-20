"""Elo-trajectory and strength-of-schedule features.

Two gaps in the current feature set, both derived from the Elo *history* rather than the
current level:
  - Elo trend (momentum): how much a team's rating has moved over its last n games. Two
    teams at the same level, one climbing and one falling, look identical to the model
    today; the slope is not recoverable from the level.
  - Recent-opponent Elo (strength of schedule): the average pre-match Elo of the opponents
    faced over the last n games. Contextualises raw form, since beating minnows and beating
    strong sides otherwise score the same points.

Leakage-safe: one chronological pass that reads each match's *pre-match* Elo from the
home_elo/away_elo columns (already computed pre-kickoff in predict.build_features), so the
trajectory matches production exactly with no second Elo rule. Per team it keeps the ordered
history of its own and its opponents' pre-match Elos, updated only for *played* matches (as
build_features updates its own histories). Each match sees only its prior games. NaN on a
team's debut (TabPFN handles NaN natively).
"""
from collections import defaultdict

import numpy as np
import pandas as pd

# home/away/diff for two trend windows plus one strength-of-schedule window
ELOFORM_FEATURES = [
    "home_elo_trend5", "away_elo_trend5", "elo_trend5_diff",
    "home_elo_trend10", "away_elo_trend10", "elo_trend10_diff",
    "home_opp_elo10", "away_opp_elo10", "opp_elo10_diff",
]
ELOFORM_LITE = ["elo_trend5_diff", "elo_trend10_diff", "opp_elo10_diff"]


def add_elo_form(df, short=5, long=10):
    """Return df with Elo-trend (momentum) and recent-opponent-Elo (strength-of-schedule)
    columns. Reads pre-match Elo from the existing home_elo/away_elo columns; df must be
    sorted chronologically (predict.load_data already sorts by date)."""
    assert "home_elo" in df and "away_elo" in df, "run build_features first"
    lvl = defaultdict(list)   # team -> ordered pre-match Elo levels of its past played games
    opp = defaultdict(list)   # team -> ordered pre-match Elo of the opponents it faced

    def trend(team, cur, n):
        h = lvl[team]
        # change over the last min(n, available) games; NaN only on debut
        return cur - h[-min(n, len(h))] if h else np.nan

    def sos(team, n):
        o = opp[team]
        return float(np.mean(o[-n:])) if o else np.nan

    rows = []
    for r in df.itertuples():
        he, ae = r.home_elo, r.away_elo
        rows.append({
            "home_elo_trend5": trend(r.home_team, he, short),
            "away_elo_trend5": trend(r.away_team, ae, short),
            "home_elo_trend10": trend(r.home_team, he, long),
            "away_elo_trend10": trend(r.away_team, ae, long),
            "home_opp_elo10": sos(r.home_team, long),
            "away_opp_elo10": sos(r.away_team, long),
        })
        # record this match's pre-match levels into both teams' histories, played matches only
        if not np.isnan(r.home_score):
            lvl[r.home_team].append(he); lvl[r.away_team].append(ae)
            opp[r.home_team].append(ae); opp[r.away_team].append(he)

    out = pd.DataFrame(rows, index=df.index)
    out["elo_trend5_diff"] = out["home_elo_trend5"] - out["away_elo_trend5"]
    out["elo_trend10_diff"] = out["home_elo_trend10"] - out["away_elo_trend10"]
    out["opp_elo10_diff"] = out["home_opp_elo10"] - out["away_opp_elo10"]
    return df.join(out)
