"""Per-fixture context-selection schemes for TabPFN (dimension-3 sweep).

Each selector takes the leakage-safe `train` pool (already filtered to matches before the
fixture's round) and one fixture row, and returns the context rows to fit TabPFN on, plus
a `signature`. Fixtures sharing a signature share an identical context, so the harness can
fit TabPFN once per distinct context instead of once per fixture.
"""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from predict import FEATURES

DATA_RICH_THRESH = 50    # a team with fewer prior matches than this is "data-poor"
KNN_K = 4000             # similarity context size


def recent(train, fixture, max_train, **kw):
    """Control: the current global behavior, most-recent matches of any type."""
    return train.tail(max_train), "recent"


def data_richness(train, fixture, max_train, thresh=DATA_RICH_THRESH, **kw):
    """Data-poor team -> broaden context (all recent, incl. friendlies); else narrow to
    tournament/neutral. Implements the 'unknown country pulls friendlies' idea."""
    h = ((train["home_team"] == fixture["home_team"]) | (train["away_team"] == fixture["home_team"])).sum()
    a = ((train["home_team"] == fixture["away_team"]) | (train["away_team"] == fixture["away_team"])).sum()
    if min(h, a) < thresh:
        return train.tail(max_train), "broad"
    narrow = train[(train["importance"] >= 45) | (train["neutral"] == 1)].tail(max_train)
    return narrow, "narrow"


def per_team(train, fixture, max_train, **kw):
    """The two teams' own prior matches plus a capped recent general pool."""
    pair = [fixture["home_team"], fixture["away_team"]]
    mask = train["home_team"].isin(pair) | train["away_team"].isin(pair)
    pool = pd.concat([train[mask], train.tail(max_train // 2)])
    pool = pool[~pool.index.duplicated()]
    return pool, ("pair",) + tuple(sorted(pair))


def similarity(train, fixture, max_train, knn_k=KNN_K, **kw):
    """Local-context kNN: nearest training rows to the fixture in standardized feature
    space (the doValueClassifier local-context pattern)."""
    pool = train.tail(max_train)
    sc = StandardScaler().fit(np.nan_to_num(pool[FEATURES].to_numpy(float)))
    Xs = sc.transform(np.nan_to_num(pool[FEATURES].to_numpy(float)))
    q = sc.transform(np.nan_to_num(fixture[FEATURES].to_numpy(float)).reshape(1, -1))
    k = min(knn_k, len(pool))
    idx = NearestNeighbors(n_neighbors=k).fit(Xs).kneighbors(q, return_distance=False)[0]
    return pool.iloc[idx], ("sim", int(fixture.name))


SELECTORS = {"recent": recent, "data_richness": data_richness,
             "per_team": per_team, "similarity": similarity}
