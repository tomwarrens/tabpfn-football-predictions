"""Infer group assignments and match relevance (stakes) within tournament finals.

results.csv has no group column, so groups are recovered from the group-stage schedule:
inside one finals instance every team plays only its own group, so the teams form one
connected component per group (a complete graph on 3-5 teams). Union-find on the group-stage
co-appearances recovers the groups deterministically.

On top of groups we compute point-in-time standings and a per-match relevance in [0,1]:
a final-matchday group game is a "dead rubber" (low relevance) when neither side's advancement
can change with the result. Relevance is then usable to down-weight stale results when building
strength ratings (the part with a knockout-prediction payoff).
"""
import pandas as pd

from rounds import infer_rounds


def _components(edges):
    """Union-find connected components over an iterable of (a, b) pairs -> {node: root}."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:      # path compression
            parent[x], x = root, parent[x]
        return root

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return {n: find(n) for n in parent}


def infer_groups(df):
    """Series aligned to df.index: a group id like 'FIFA World Cup-2018-G0' for group-stage
    rows of registered finals, <NA> elsewhere. Groups ordered by their alphabetically-first team."""
    rnd = infer_rounds(df)
    out = pd.Series(pd.NA, index=df.index, dtype=object)
    grp = df[rnd == "group"]
    for (tournament, year), sub in grp.groupby([grp["tournament"], grp["date"].dt.year]):
        comp = _components(zip(sub["home_team"], sub["away_team"]))
        roots = sorted(set(comp.values()), key=lambda r: min(t for t, c in comp.items() if c == r))
        gid = {r: f"{tournament}-{year}-G{i}" for i, r in enumerate(roots)}
        out.loc[sub.index] = [gid[comp[t]] for t in sub["home_team"]]
    return out


def final_matchday_mask(df):
    """Boolean Series aligned to df.index: True for a group match that is the last group game
    for BOTH its teams (matchday 3 in a 4-team group), where 'rest the starters' dead rubbers
    concentrate. A cheap superset of true dead rubbers (no qualification logic needed)."""
    g = infer_groups(df)
    sub = df.loc[g.notna()].assign(_g=g[g.notna()])
    long = pd.concat([
        pd.DataFrame({"idx": sub.index, "g": sub["_g"].to_numpy(),
                      "team": sub["home_team"].to_numpy(), "date": sub["date"].to_numpy()}),
        pd.DataFrame({"idx": sub.index, "g": sub["_g"].to_numpy(),
                      "team": sub["away_team"].to_numpy(), "date": sub["date"].to_numpy()}),
    ], ignore_index=True)
    long["is_last"] = long["date"] == long.groupby(["g", "team"])["date"].transform("max")
    cnt = long.groupby("idx")["is_last"].sum()
    mask = pd.Series(False, index=df.index)
    mask.loc[cnt[cnt == 2].index] = True
    return mask


def group_report(df):
    """For each inferred group, the member teams (sanity check against published draws)."""
    g = infer_groups(df)
    d = df.assign(group=g)
    rows = []
    for gid, sub in d[d["group"].notna()].groupby("group"):
        teams = sorted(set(sub["home_team"]) | set(sub["away_team"]))
        rows.append((gid, len(teams), len(sub), ", ".join(teams)))
    return pd.DataFrame(rows, columns=["group", "n_teams", "n_matches", "teams"])


if __name__ == "__main__":
    from predict import load_data
    df = load_data()
    rep = group_report(df)
    wc18 = rep[rep["group"].str.contains("World Cup-2018")]
    print("Inferred World Cup 2018 groups:")
    for _, r in wc18.iterrows():
        print(f"  {r['group']:<28} ({r['n_teams']} teams, {r['n_matches']} matches): {r['teams']}")
    print("\nGroup-size distribution across all registered finals:")
    print(rep.groupby(["n_teams"]).size().rename("n_groups").to_string())
    bad = rep[(rep["n_teams"] < 3) | (rep["n_teams"] > 6)]
    print(f"\nsuspicious groups (size <3 or >6): {len(bad)}")
    if len(bad):
        print(bad.to_string())
