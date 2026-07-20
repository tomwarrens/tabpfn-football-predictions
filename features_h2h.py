"""Recent head-to-head features, added on top of the all-time h2h already in FEATURES.

The user's point: the tally between two nations matters most over the *last few* meetings.
Leakage-safe chronological pass; each match sees only prior meetings of the same pair.
"""
from collections import defaultdict

import numpy as np
import pandas as pd

RECENT_H2H_FEATURES = ["rh2h_n5", "rh2h_winrate5", "rh2h_gd5", "rh2h_gd5_recency"]


def add_recent_h2h(df, k=5):
    """Return df with last-k head-to-head columns (home-team perspective). Defaults
    (n=0 -> winrate 0.5, gd 0) mean 'no recent history', neutral between the sides."""
    h2h = defaultdict(list)
    n5, wr5, gd5, gd5r = [], [], [], []
    for r in df.itertuples():
        m = h2h[tuple(sorted((r.home_team, r.away_team)))][-k:]
        if not m:
            n5.append(0); wr5.append(0.5); gd5.append(0.0); gd5r.append(0.0)
        else:
            n = len(m)
            gds = np.array([g if h == r.home_team else -g for h, g, _ in m], float)
            n5.append(n)
            wr5.append(sum(w == r.home_team for _, _, w in m) / n)
            gd5.append(float(gds.mean()))
            gd5r.append(float(np.average(gds, weights=np.arange(1, n + 1))))  # recent weighted heavier
        if not np.isnan(r.home_score):
            gd = r.home_score - r.away_score
            winner = r.home_team if gd > 0 else (r.away_team if gd < 0 else "draw")
            h2h[tuple(sorted((r.home_team, r.away_team)))].append((r.home_team, gd, winner))
    return df.assign(rh2h_n5=n5, rh2h_winrate5=wr5, rh2h_gd5=gd5, rh2h_gd5_recency=gd5r)
