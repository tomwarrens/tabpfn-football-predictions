"""Tournament-state (group standings / incentive) features.

For matches inside a finals tournament instance (importance >= 45: World Cup, Euro, Copa,
AFCON, Asian Cup, Gold Cup, Nations League finals), each team's pre-match points, goal
difference, and matches played within that instance. Leakage-safe: state is recorded
before the match result is applied, so a match sees only earlier matches in the same
tournament. Zero for friendlies/qualifiers and for a team's first match in an instance.

These encode incentives the strength features miss: who is already safe, who must win, who
can settle for a draw, which distorts final group matches in particular.
"""
from collections import defaultdict

import numpy as np
import pandas as pd

TOURN_FEATURES = [
    "tourn_pts_diff", "home_tourn_pts", "away_tourn_pts",
    "tourn_gd_diff", "home_tourn_gd", "away_tourn_gd",
    "home_tourn_played", "away_tourn_played",
]


def add_tournament_state(df, min_importance=45.0):
    """Return df with TOURN_FEATURES columns. Requires df sorted by date with an
    `importance` column (as produced by predict.load_data)."""
    pts, gd, played = defaultdict(float), defaultdict(float), defaultdict(int)
    rows = []
    for r in df.itertuples():
        if r.importance >= min_importance:
            inst = (r.tournament, r.date.year)
            hk, ak = (inst, r.home_team), (inst, r.away_team)
            rows.append((pts[hk] - pts[ak], pts[hk], pts[ak],
                         gd[hk] - gd[ak], gd[hk], gd[ak],
                         float(played[hk]), float(played[ak])))
            if not np.isnan(r.home_score):
                d = r.home_score - r.away_score
                hp, ap = (3, 0) if d > 0 else ((0, 3) if d < 0 else (1, 1))
                pts[hk] += hp; pts[ak] += ap
                gd[hk] += d;  gd[ak] -= d
                played[hk] += 1; played[ak] += 1
        else:
            rows.append((0.0,) * len(TOURN_FEATURES))
    return df.join(pd.DataFrame(rows, index=df.index, columns=TOURN_FEATURES))
