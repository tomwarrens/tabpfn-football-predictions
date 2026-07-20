"""Collect compliant squad-strength data from Wikipedia squad pages (CC BY-SA 4.0, publishable
with attribution). For each tournament we care about, parse every team's squad table and reduce
it to per-team aggregates available 8h before kickoff (squad is fixed once announced):

    avg_age, avg_caps, total_caps, n_players

Raw HTML is cached under squad_html/ and a provenance record (URL + sha256 + retrieval date +
license) is written to squad_provenance.json, per the competition's external-data rules.

    uv run python squad_data.py            # scrape + cache + write squad_aggregates.csv
    uv run python squad_data.py --refresh  # re-download even if cached
"""
import argparse
import hashlib
import io
import json
import os
import re
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

HTML_DIR = "squad_html"
OUT = "squad_aggregates.csv"
PROV = "squad_provenance.json"
UA = "Mozilla/5.0 (TabPFN football research; squad-strength features; contact via repo)"
LICENSE = "Wikipedia text, CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)"

# (tournament-as-in-results.csv, year) -> Wikipedia squad page title
PAGES = {
    ("FIFA World Cup", 2002): "2002 FIFA World Cup squads",
    ("FIFA World Cup", 2006): "2006 FIFA World Cup squads",
    ("FIFA World Cup", 2010): "2010 FIFA World Cup squads",
    ("FIFA World Cup", 2014): "2014 FIFA World Cup squads",
    ("FIFA World Cup", 2018): "2018 FIFA World Cup squads",
    ("FIFA World Cup", 2022): "2022 FIFA World Cup squads",
    ("FIFA World Cup", 2026): "2026 FIFA World Cup squads",
    ("UEFA Euro", 2004): "UEFA Euro 2004 squads",
    ("UEFA Euro", 2008): "UEFA Euro 2008 squads",
    ("UEFA Euro", 2012): "UEFA Euro 2012 squads",
    ("UEFA Euro", 2016): "UEFA Euro 2016 squads",
    ("UEFA Euro", 2021): "UEFA Euro 2020 squads",          # "Euro 2020", played 2021
    ("UEFA Euro", 2024): "UEFA Euro 2024 squads",
    ("Copa América", 2015): "2015 Copa América squads",
    ("Copa América", 2016): "Copa América Centenario squads",
    ("Copa América", 2019): "2019 Copa América squads",
    ("Copa América", 2021): "2021 Copa América squads",
    ("Copa América", 2024): "2024 Copa América squads",
}

HEAD = re.compile(r'<h([1-6])\b[^>]*\bid="([^"]*)"[^>]*>(.*?)</h\1>', re.DOTALL)
SKIP = ("group ", "references", "notes", "statistics", "squads", "contents", "see also",
        "coaches", "coach", "player representation", "age", "goalscorers", "own goals",
        "by ", "total", "key", "draw", "venues", "officials", "format")


def fetch(title, refresh):
    os.makedirs(HTML_DIR, exist_ok=True)
    path = os.path.join(HTML_DIR, re.sub(r"[^A-Za-z0-9]+", "_", title) + ".html")
    if refresh or not os.path.exists(path):
        url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        html = urllib.request.urlopen(req, timeout=40).read().decode("utf-8", "replace")
        with open(path, "w") as f:
            f.write(html)
    with open(path) as f:
        return path, f.read()


def parse_squads(html):
    """Return {team_name: squad_DataFrame} by slicing the page at each heading and taking the
    first table that has both Caps and Club columns."""
    hs = [(m.start(), re.sub("<.*?>", "", m.group(3)).strip()) for m in HEAD.finditer(html)]
    hs.append((len(html), ""))
    out = {}
    for i in range(len(hs) - 1):
        pos, txt = hs[i]
        if not txt or txt.lower().startswith(SKIP):
            continue
        try:
            tbs = pd.read_html(io.StringIO(html[pos:hs[i + 1][0]]), flavor="lxml")
        except Exception:
            continue
        for t in tbs:
            cols = " ".join(str(c) for c in t.columns).lower()
            if "caps" in cols and "club" in cols and "player" in cols:
                out.setdefault(txt, t)
                break
    return out


def aggregate(team, df):
    dob = next(c for c in df.columns if "birth" in str(c).lower() or "age" in str(c).lower())
    capcol = next(c for c in df.columns if str(c).lower() == "caps" or "caps" in str(c).lower())
    age = pd.to_numeric(df[dob].astype(str).str.extract(r"aged\s+(\d+)")[0], errors="coerce")
    caps = pd.to_numeric(df[capcol].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    return {"team": team, "n_players": int(df.shape[0]),
            "avg_age": float(age.mean()), "avg_caps": float(caps.mean()),
            "total_caps": float(caps.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    res = pd.read_csv("results.csv", parse_dates=["date"])
    rows, prov = [], []
    for (tourn, year), title in PAGES.items():
        start = res[(res.tournament == tourn) & (res.date.dt.year == year)]["date"].min()
        try:
            path, html = fetch(title, args.refresh)
        except Exception as e:
            print(f"  SKIP {title}: fetch failed ({e})")
            continue
        squads = parse_squads(html)
        for team, sdf in squads.items():
            agg = aggregate(team, sdf)
            agg.update(tournament=tourn, year=year,
                       start_date=(start.date().isoformat() if pd.notna(start) else None))
            rows.append(agg)
        prov.append({"title": title, "tournament": tourn, "year": year, "teams": len(squads),
                     "sha256": hashlib.sha256(html.encode("utf-8", "replace")).hexdigest(),
                     "file": path})
        print(f"  {title:<34} teams={len(squads):>2}  start={start.date() if pd.notna(start) else '?'}")

    out = pd.DataFrame(rows)[["tournament", "year", "start_date", "team",
                              "n_players", "avg_age", "avg_caps", "total_caps"]]
    out.to_csv(OUT, index=False)
    json.dump({"source": "en.wikipedia.org squad pages", "license": LICENSE,
               "retrieved": str(pd.Timestamp.now()), "pages": prov}, open(PROV, "w"), indent=2)
    print(f"\nwrote {OUT}: {len(out)} team-rows across {out.year.nunique()} years, "
          f"{out.groupby(['tournament','year']).ngroups} tournaments")
    print(f"avg_age range {out.avg_age.min():.1f}-{out.avg_age.max():.1f}, "
          f"avg_caps range {out.avg_caps.min():.0f}-{out.avg_caps.max():.0f}")


if __name__ == "__main__":
    main()
