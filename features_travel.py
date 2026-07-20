"""Travel / climate burden features, the orthogonal-to-strength signal: how far each team
travelled to the venue, how big a jet-lag (longitude) shift it faces, and how much altitude
it must absorb versus its home. Built from geo.py (public coordinates), so it reproduces with
no external fetch.

Per match we look up the venue city and each team's home point and derive, from home's and
away's perspective:
  - travel distance (great-circle km, home and away, and the home-minus-away diff)
  - jet-lag proxy = |longitude shift| / 15  (hours, home, away, diff)
  - venue altitude (km) and each side's altitude *gap* vs its home (positive = climbing), diff

Sign convention matches the other *_diff features: diff = home_value - away_value, so a positive
travel/jetlag/alt diff means the home side carries the larger burden.

    from features_travel import add_travel, TRAVEL_FEATURES, TRAVEL_LITE
"""
import numpy as np
import pandas as pd

from geo import TEAM, VENUE, haversine_km

TRAVEL_FEATURES = ["home_travel_km", "away_travel_km", "travel_km_diff",
                   "home_jetlag_h", "away_jetlag_h", "jetlag_h_diff",
                   "venue_alt_km", "home_alt_gap_km", "away_alt_gap_km", "alt_gap_diff"]
# parsimonious variant: just the home-vs-away asymmetries plus shared altitude
TRAVEL_LITE = ["travel_km_diff", "jetlag_h_diff", "venue_alt_km", "alt_gap_diff"]


def _venue(city, country):
    """Venue (lat, lon, elev_m): city table first, else the host country's capital if known."""
    if city in VENUE:
        return VENUE[city]
    if country in TEAM:
        return TEAM[country]
    return None


def _jetlag_h(lon_a, lon_b):
    d = abs(lon_a - lon_b)
    if d > 180:
        d = 360 - d
    return d / 15.0


def add_travel(df):
    """Attach travel/climate features. Rows whose team or venue lacks coordinates get NaN
    (TabPFN v3 handles missing values natively, as in the squad experiment)."""
    nan = float("nan")
    cols = {c: [] for c in TRAVEL_FEATURES}
    for r in df.itertuples():
        home, away = TEAM.get(r.home_team), TEAM.get(r.away_team)
        ven = _venue(getattr(r, "city", None), getattr(r, "country", None))
        if home is None or away is None or ven is None:
            for c in TRAVEL_FEATURES:
                cols[c].append(nan)
            continue
        vlat, vlon, velev = ven
        ht = haversine_km(home[0], home[1], vlat, vlon)
        at = haversine_km(away[0], away[1], vlat, vlon)
        hj = _jetlag_h(home[1], vlon)
        aj = _jetlag_h(away[1], vlon)
        valt = velev / 1000.0
        hgap = (velev - home[2]) / 1000.0
        agap = (velev - away[2]) / 1000.0
        vals = [ht, at, ht - at, hj, aj, hj - aj, valt, hgap, agap, hgap - agap]
        for c, v in zip(TRAVEL_FEATURES, vals):
            cols[c].append(v)
    return df.join(pd.DataFrame(cols, index=df.index))


if __name__ == "__main__":  # coverage check on KO matches
    from rounds import KO_ROUNDS, infer_rounds
    from validate import load_feats
    feats = add_travel(load_feats(False))
    feats["round"] = infer_rounds(feats)
    ko = feats[feats["round"].isin(KO_ROUNDS) & (feats["date"].dt.year >= 2002)]
    print("KO-match coverage (should be ~1.0):")
    print(ko[TRAVEL_FEATURES].notna().mean().round(3).to_string())
    print("\nall-rows coverage:")
    print(feats[TRAVEL_FEATURES].notna().mean().round(3).to_string())
    sample = ko[ko["date"].dt.year == 2026][["home_team", "away_team", "city",
              "travel_km_diff", "jetlag_h_diff", "venue_alt_km", "alt_gap_diff"]]
    print(f"\n2026 R32 sample ({len(sample)} rows):")
    print(sample.head(16).to_string(index=False))
