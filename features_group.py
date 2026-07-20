"""Cross-row group features: aggregate Elo through groups (confederation, global distribution)
as-of each match date, plus the confederation matchup.

Motivation: TabPFN does in-context learning across rows but is not handed group aggregates unless
we compute them. Every feature we tried before was within-team history, which the per_team context
already contains. These are cross-sectional: they place a fixture's two teams inside the *current
population of active national teams*, structure the per_team context does not hold (its rows are
historical matches, not a snapshot of where every team sits today).

Groups / aggregates (all as-of the match date, over teams that played within the last 24 months):
  - global Elo percentile and gap to the current top-10 mean (distribution position)
  - confederation mean Elo, and the team's Elo minus its confederation mean (dominance of its pool)
  - confederation matchup: same-confederation flag + confederation codes

Leakage-safe: one chronological pass that *replays* the production Elo update (copied from
predict.build_features and asserted equal to the home_elo/away_elo columns), so the running
cross-section is consistent with the ratings the model uses. Aggregation is over Elo (a feature),
not the outcome, so there is no target leakage. NaN where a team is unmapped or has no active pool.

Confederation membership is a public fact (current FIFA/confederation rosters), hardcoded and thus
reproducible with no external fetch, like the geo coordinates.
"""
from collections import defaultdict

import numpy as np
import pandas as pd

# --- confederation membership (dataset spellings; historical entities mapped to their confed) ---
_CONFED_TEAMS = {
    "UEFA": [
        "Albania", "Andorra", "Armenia", "Austria", "Azerbaijan", "Belarus", "Belgium",
        "Bosnia and Herzegovina", "Bulgaria", "Croatia", "Cyprus", "Czech Republic", "Czechoslovakia",
        "Denmark", "England", "Estonia", "Faroe Islands", "Finland", "France", "Georgia", "Germany",
        "German DR", "Gibraltar", "Greece", "Hungary", "Iceland", "Republic of Ireland", "Israel",
        "Italy", "Kazakhstan", "Kosovo", "Latvia", "Liechtenstein", "Lithuania", "Luxembourg", "Malta",
        "Moldova", "Montenegro", "Netherlands", "North Macedonia", "Northern Ireland", "Norway",
        "Poland", "Portugal", "Romania", "Russia", "San Marino", "Scotland", "Serbia", "Slovakia",
        "Slovenia", "Spain", "Sweden", "Switzerland", "Turkey", "Ukraine", "Wales", "Yugoslavia",
        "Soviet Union",
    ],
    "CONMEBOL": [
        "Argentina", "Bolivia", "Brazil", "Chile", "Colombia", "Ecuador", "Paraguay", "Peru",
        "Uruguay", "Venezuela",
    ],
    "CONCACAF": [
        "Canada", "Costa Rica", "Cuba", "Curaçao", "Dominican Republic", "El Salvador", "Guatemala",
        "Haiti", "Honduras", "Jamaica", "Mexico", "Nicaragua", "Panama", "Trinidad and Tobago",
        "United States", "Antigua and Barbuda", "Aruba", "Bahamas", "Barbados", "Belize", "Bermuda",
        "British Virgin Islands", "Cayman Islands", "Dominica", "Grenada", "Guyana", "Montserrat",
        "Puerto Rico", "Saint Kitts and Nevis", "Saint Lucia", "Saint Vincent and the Grenadines",
        "Sint Maarten", "Suriname", "Turks and Caicos Islands", "United States Virgin Islands",
        "Anguilla", "Bonaire", "Martinique", "Guadeloupe", "French Guiana", "Saint Martin",
    ],
    "CAF": [
        "Algeria", "Angola", "Benin", "Botswana", "Burkina Faso", "Burundi", "Cameroon", "Cape Verde",
        "Central African Republic", "Chad", "Comoros", "Congo", "DR Congo", "Djibouti", "Egypt",
        "Equatorial Guinea", "Eritrea", "Eswatini", "Ethiopia", "Gabon", "Gambia", "Ghana", "Guinea",
        "Guinea-Bissau", "Ivory Coast", "Kenya", "Lesotho", "Liberia", "Libya", "Madagascar", "Malawi",
        "Mali", "Mauritania", "Mauritius", "Morocco", "Mozambique", "Namibia", "Niger", "Nigeria",
        "Rwanda", "São Tomé and Príncipe", "Senegal", "Seychelles", "Sierra Leone", "Somalia",
        "South Africa", "South Sudan", "Sudan", "Tanzania", "Togo", "Tunisia", "Uganda", "Zambia",
        "Zimbabwe", "Zanzibar", "Réunion",
    ],
    "AFC": [
        "Afghanistan", "Australia", "Bahrain", "Bangladesh", "Bhutan", "Brunei", "Cambodia", "China",
        "Taiwan", "Guam", "Hong Kong", "India", "Indonesia", "Iran", "Iraq", "Japan", "Jordan",
        "Kuwait", "Kyrgyzstan", "Laos", "Lebanon", "Macau", "Malaysia", "Maldives", "Mongolia",
        "Myanmar", "Nepal", "North Korea", "Oman", "Pakistan", "Palestine", "Philippines", "Qatar",
        "Saudi Arabia", "Singapore", "South Korea", "Sri Lanka", "Syria", "Tajikistan", "Thailand",
        "Timor-Leste", "Turkmenistan", "United Arab Emirates", "Uzbekistan", "Vietnam",
        "Vietnam Republic", "Yemen",
    ],
    "OFC": [
        "American Samoa", "Cook Islands", "Fiji", "New Caledonia", "New Zealand", "Papua New Guinea",
        "Samoa", "Solomon Islands", "Tahiti", "Tonga", "Vanuatu", "Tuvalu",
    ],
}
CONFED = {t: c for c, ts in _CONFED_TEAMS.items() for t in ts}
CONFED_CODE = {"UEFA": 0, "CONMEBOL": 1, "CONCACAF": 2, "CAF": 3, "AFC": 4, "OFC": 5}

CONFED_FEATURES = ["same_confed", "home_confed_code", "away_confed_code"]
GROUPELO_FEATURES = [
    "home_elo_pctile", "away_elo_pctile", "elo_gap_top10_home", "elo_gap_top10_away",
    "home_confed_elo_mean", "away_confed_elo_mean", "home_elo_vs_confed", "away_elo_vs_confed",
]
GROUP_FEATURES = CONFED_FEATURES + GROUPELO_FEATURES
GROUP_LITE = ["same_confed", "home_elo_pctile", "away_elo_pctile",
              "home_elo_vs_confed", "away_elo_vs_confed"]

ACTIVE_DAYS = 730   # a team counts toward the cross-section if it played within this window


def _code(team):
    c = CONFED.get(team)
    return CONFED_CODE[c] if c is not None else np.nan


def add_confed_matchup(df):
    """Confederation-matchup columns only (same_confed + confed codes): pure functions of the team
    names and the confederation map, no Elo replay. Values match add_group_features exactly; this is
    the cheap path used by the routed production model (predict.predict_per_team). same_confed is NaN
    when either team is unmapped."""
    hc, ac = df["home_team"].map(CONFED), df["away_team"].map(CONFED)
    both = hc.notna() & ac.notna()
    return df.assign(
        home_confed_code=hc.map(CONFED_CODE),
        away_confed_code=ac.map(CONFED_CODE),
        same_confed=np.where(both, (hc == ac).astype(float), np.nan),
    )


def add_group_features(df):
    """Return df with cross-row group-Elo and confederation-matchup columns. Replays the
    production Elo update so the cross-section matches the model's ratings; asserts equality
    with the home_elo column. df must be chronologically sorted (load_data sorts by date)."""
    assert "home_elo" in df, "run build_features first"
    import bisect

    from predict import HOME_ADV   # lazy: avoids a predict <-> features_group import cycle

    elo = defaultdict(lambda: 1500.0)
    last_ord = {}                       # team -> ordinal date of last played match
    max_disc = 0.0
    rows = []
    for r in df.itertuples():
        h, a = r.home_team, r.away_team
        he, ae = elo[h], elo[a]
        max_disc = max(max_disc, abs(he - r.home_elo), abs(ae - r.away_elo))
        d_ord = r.date.toordinal()

        # cross-section over teams active within the window: one pass builds both the sorted
        # Elo list (percentile / top-10) and per-confederation sums
        active, csum, ccnt = [], defaultdict(float), defaultdict(int)
        for t, lo in last_ord.items():
            if d_ord - lo <= ACTIVE_DAYS:
                e = elo[t]
                active.append(e)
                c = CONFED.get(t)
                if c is not None:
                    csum[c] += e
                    ccnt[c] += 1
        cmean = {c: csum[c] / ccnt[c] for c in ccnt}

        if active:
            srt = sorted(active)
            n = len(srt)
            top10 = np.mean(srt[-10:])
            h_pct, a_pct = bisect.bisect_right(srt, he) / n, bisect.bisect_right(srt, ae) / n
        else:
            top10 = np.nan
            h_pct = a_pct = np.nan

        hc, ac = CONFED.get(h), CONFED.get(a)
        hcm, acm = cmean.get(hc, np.nan), cmean.get(ac, np.nan)
        rows.append({
            "same_confed": (float(hc == ac) if hc is not None and ac is not None else np.nan),
            "home_confed_code": _code(h), "away_confed_code": _code(a),
            "home_elo_pctile": h_pct, "away_elo_pctile": a_pct,
            "elo_gap_top10_home": he - top10, "elo_gap_top10_away": ae - top10,
            "home_confed_elo_mean": hcm, "away_confed_elo_mean": acm,
            "home_elo_vs_confed": he - hcm, "away_elo_vs_confed": ae - acm,
        })

        # replay the production Elo update (predict.build_features), played matches only
        if not np.isnan(r.home_score):
            adj = HOME_ADV * (1 - r.neutral)
            gd = r.home_score - r.away_score
            exp = 1 / (1 + 10 ** ((ae - he - adj) / 400))
            s = 1.0 if gd > 0 else (0.0 if gd < 0 else 0.5)
            g = 1.0 if abs(gd) <= 1 else (1.5 if abs(gd) == 2 else (11 + abs(gd)) / 8)
            delta = r.importance * g * (s - exp)
            elo[h] += delta
            elo[a] -= delta
            last_ord[h] = last_ord[a] = d_ord

    assert max_disc < 1e-6, f"Elo replay diverged from home_elo column (max {max_disc:.2e})"
    return df.join(pd.DataFrame(rows, index=df.index))
