"""Infer stage/round labels from results.csv (which has no stage column) for the major
neutral tournaments we validate on: World Cup, European Championship, Copa America.

Deterministic per (tournament, year). Completed tournaments are labeled from the back: the
last sum(knockout) matches are the bracket, everything earlier is the group stage, which
absorbs the varying group sizes (Copa has run 18/20/24 group matches). The in-progress
2026 World Cup is labeled group-first so its knockout rounds attach as they are played.

Brackets covered:
- World Cup 32-team (1998-2022): R16, QF, SF, third_place, final.
- World Cup 48-team (2026): R32, R16, QF, SF, third_place, final.
- Euro 24-team (2016, 2021, 2024): R16, QF, SF, final (no third-place game).
- Copa America (2015, 2016, 2019, 2021, 2024): QF, SF, third_place, final.
"""
import pandas as pd

WC32_YEARS = [1998, 2002, 2006, 2010, 2014, 2018, 2022]
EURO24_YEARS = [2016, 2021, 2024]
COPA_YEARS = [2015, 2016, 2019, 2021, 2024]
# 8-team Confederations Cup (2 groups of 4, then SF/3rd/final): every KO game is inter-confederation.
CONFED_CUP_YEARS = [1997, 1999, 2001, 2003, 2005, 2009, 2013, 2017]
CLEAN_WC_YEARS = WC32_YEARS  # kept for existing callers/tests

KO_ROUNDS = ["R32", "R16", "QF", "SF", "third_place", "final"]
WC48_GROUP = 72  # 12 groups of 4

# Knockout bracket per format, first KO round -> final (counts). Group = everything before.
KO_TAIL = {
    "wc32":   [("R16", 8), ("QF", 4), ("SF", 2), ("third_place", 1), ("final", 1)],
    "wc48":   [("R32", 32), ("R16", 16), ("QF", 8), ("SF", 4), ("third_place", 1), ("final", 1)],
    "euro24": [("R16", 8), ("QF", 4), ("SF", 2), ("final", 1)],
    "copa":   [("QF", 4), ("SF", 2), ("third_place", 1), ("final", 1)],
    "confed": [("SF", 2), ("third_place", 1), ("final", 1)],
}


def _plan_key(tournament, year):
    if tournament == "FIFA World Cup":
        if year in WC32_YEARS:
            return "wc32"
        if year == 2026:
            return "wc48"
    if tournament == "UEFA Euro" and year in EURO24_YEARS:
        return "euro24"
    if tournament == "Copa América" and year in COPA_YEARS:
        return "copa"
    if tournament == "Confederations Cup" and year in CONFED_CUP_YEARS:
        return "confed"
    return None


def _assign_forward(n, plan):
    labels = []
    for name, size in plan:
        if len(labels) >= n:
            break
        labels += [name] * min(size, n - len(labels))
    return labels


def infer_rounds(df):
    """Series of round labels aligned to df.index; non-registered matches are 'na'."""
    out = pd.Series("na", index=df.index, dtype=object)
    for (tournament, year), grp in df.groupby([df["tournament"], df["date"].dt.year]):
        key = _plan_key(tournament, year)
        if key is None:
            continue
        ordered = grp.sort_values("date", kind="mergesort").index
        n = len(ordered)
        tail = KO_TAIL[key]
        n_ko = sum(c for _, c in tail)
        if key == "wc48":                       # in-progress: group first, KO as played
            labels = ["group"] * min(WC48_GROUP, n)
            labels += _assign_forward(n - len(labels), tail)
        else:                                   # completed: bracket is the last n_ko matches
            labels = ["group"] * max(0, n - n_ko) + _assign_forward(n_ko, tail)
        out.loc[ordered] = labels[:n]
    return out


def check_counts(df):
    """Per-round match counts for each registered tournament instance (sanity check)."""
    d = df.copy()
    d["round"] = infer_rounds(df)
    reg = d[d["round"] != "na"]
    table = (reg.groupby([reg["tournament"], reg["date"].dt.year, "round"]).size()
             .unstack(fill_value=0))
    return table[[c for c in ["group"] + KO_ROUNDS if c in table.columns]]


if __name__ == "__main__":
    from predict import load_data
    print(check_counts(load_data()).to_string())
