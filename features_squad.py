"""Squad-strength match features from squad_aggregates.csv (built by squad_data.py).

Each team's tournament squad snapshots (avg_age, avg_caps) form a time series; for any match we
asof-join the latest snapshot whose tournament started on or before the match date (backward, so
no leakage), for both home and away. Snapshots forward-fill onto later friendlies/qualifiers too,
treating squad age/experience as a slowly-varying team attribute.

    from features_squad import add_squad, SQUAD_FEATURES
"""
import pandas as pd

SQUAD_FEATURES = ["age_diff", "caps_diff",
                  "home_avg_age", "away_avg_age", "home_avg_caps", "away_avg_caps"]
AGG = "squad_aggregates.csv"


def _snapshots():
    s = pd.read_csv(AGG, parse_dates=["start_date"])
    s = s.dropna(subset=["start_date"]).sort_values("start_date")
    return s[["team", "start_date", "avg_age", "avg_caps"]]


def add_squad(df):
    """Attach home/away squad aggregates (asof by date) plus age_diff / caps_diff."""
    snap = _snapshots()
    out = df.sort_values("date").reset_index()           # keep original index to restore order
    for side in ("home", "away"):
        s = snap.rename(columns={"team": f"{side}_team",
                                 "avg_age": f"{side}_avg_age", "avg_caps": f"{side}_avg_caps"})
        out = pd.merge_asof(out, s, left_on="date", right_on="start_date",
                            by=f"{side}_team", direction="backward")
        out = out.drop(columns="start_date")
    out["age_diff"] = out["home_avg_age"] - out["away_avg_age"]
    out["caps_diff"] = out["home_avg_caps"] - out["away_avg_caps"]
    return out.set_index("index").sort_index().rename_axis(df.index.name)


if __name__ == "__main__":  # quick coverage check
    from predict import build_features, load_data
    df = add_squad(build_features(load_data()))
    cov = df[SQUAD_FEATURES].notna().mean()
    print("non-null coverage:\n", cov.to_string())
    ko = df[(df.tournament == "FIFA World Cup") & (df.date.dt.year == 2026)]
    print("\n2026 WC rows with squad features:", int(ko["age_diff"].notna().sum()), "of", len(ko))
    print(ko[["home_team", "away_team", "home_avg_age", "away_avg_age",
              "home_avg_caps", "away_avg_caps"]].head(6).to_string())
