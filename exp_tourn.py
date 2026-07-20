"""A/B: do tournament-state features cut World Cup log-loss?

Compares TabPFN on the base feature set vs base + tournament-state, on the same
leakage-safe folds, with a matchday-3 (final group game) breakdown where incentives bite.

    uv run python validate.py     # build the feature cache first
    uv run python exp_tourn.py
"""
import numpy as np

from predict import FEATURES, MAX_TRAIN
from features_tourn import add_tournament_state, TOURN_FEATURES
from validate import load_feats, make_folds, run_fold, log_loss, accuracy, ece


def main():
    feats = add_tournament_state(load_feats())
    played = feats[feats["outcome"].notna()].copy()
    folds = make_folds(played, {"wc2026", "worldcups"}, 6)
    print(f"{len(folds)} folds: " + ", ".join(n for n, _, _ in folds))

    sets = {"base": list(FEATURES), "base+tourn": list(FEATURES) + TOURN_FEATURES}
    store = {k: {"y": [], "p": []} for k in sets}
    md3 = []
    for name, train, test in folds:
        md3.append((test["home_tourn_played"].values == 2) & (test["away_tourn_played"].values == 2))
        cells = []
        for k, feat in sets.items():
            y, preds = run_fold(train, test, MAX_TRAIN, {}, features=feat)
            store[k]["y"].append(y)
            store[k]["p"].append(preds["tabpfn"])
            cells.append(f"{k}={log_loss(y, preds['tabpfn']):.3f}")
        print(f"  {name:<22} " + "  ".join(cells))

    mask = np.concatenate(md3)
    print("\n=== pooled across folds ===")
    for k in sets:
        Y, P = np.concatenate(store[k]["y"]), np.vstack(store[k]["p"])
        print(f"  {k:<12} log-loss {log_loss(Y, P):.4f}  acc {accuracy(Y, P):.3f}  ece {ece(Y, P):.3f}")
    print(f"\n=== matchday-3 final group games only (n={int(mask.sum())}) ===")
    for k in sets:
        Y, P = np.concatenate(store[k]["y"]), np.vstack(store[k]["p"])
        print(f"  {k:<12} log-loss {log_loss(Y[mask], P[mask]):.4f}")


if __name__ == "__main__":
    main()
