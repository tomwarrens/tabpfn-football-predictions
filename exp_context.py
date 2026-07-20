"""Custom-context experiment: does selecting the TabPFN context by match type
(finals / neutral / World Cup) beat the recency tail on the World Cup folds?

Each strategy still trains only on matches before the test window (leakage-safe); it just
changes which of those matches enter the in-context training pool. Bar to beat: recent-pool
base 0.978, Elo-only 0.977.

    uv run python validate.py     # build the feature cache first
    uv run python exp_context.py
"""
import numpy as np

from predict import FEATURES, MAX_TRAIN
from features_tourn import add_tournament_state, TOURN_FEATURES
from validate import (load_feats, make_folds, fit_tabpfn, to_canonical,
                      log_loss, accuracy, ece)

STRATEGIES = ["recent", "finals", "neutral", "worldcup"]


def pool_for(strategy, train, max_train):
    if strategy == "recent":
        return train.tail(max_train)
    if strategy == "finals":
        return train[train["importance"] >= 45].tail(max_train)
    if strategy == "neutral":
        return train[train["neutral"] == 1].tail(max_train)
    if strategy == "worldcup":
        return train[train["tournament"] == "FIFA World Cup"].tail(max_train)
    raise ValueError(strategy)


def main():
    feats = add_tournament_state(load_feats())
    played = feats[feats["outcome"].notna()].copy()
    folds = make_folds(played, {"wc2026", "worldcups"}, 6)
    print("folds:", ", ".join(n for n, _, _ in folds))

    for set_name, feat in [("base", list(FEATURES)),
                           ("base+tourn", list(FEATURES) + TOURN_FEATURES)]:
        print(f"\n### feature set: {set_name}")
        for strat in STRATEGIES:
            ys, ps, sizes = [], [], []
            for name, train, test in folds:
                pool = pool_for(strat, train, MAX_TRAIN)
                if len(pool) < 100:
                    continue
                sizes.append(len(pool))
                clf = fit_tabpfn(pool, features=feat)
                ys.append(test["outcome"].values)
                ps.append(to_canonical(clf.predict_proba(test[feat].values), clf.classes_))
            Y, P = np.concatenate(ys), np.vstack(ps)
            print(f"  {strat:<10} pool~{int(np.mean(sizes)):>5}  log-loss {log_loss(Y, P):.4f}  "
                  f"acc {accuracy(Y, P):.3f}  ece {ece(Y, P):.3f}")


if __name__ == "__main__":
    main()
