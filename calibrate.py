"""Calibration analysis (part C): does softening TabPFN's probabilities cut log-loss?

Reads the out-of-fold predictions from validate.py and evaluates post-hoc calibrators
(temperature scaling and base-rate balancing). Temperature is fit leave-one-fold-out,
so the reported improvement is honest rather than the calibrator overfitting its own
tuning data. The global T (fit on all folds) is the value to ship.

Usage:
    uv run python validate.py        # produces validation_oof.csv
    uv run python calibrate.py
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from validate import LABELS, log_loss, ece

PCOLS = ["p_home_win", "p_draw", "p_away_win"]   # == LABELS order


def temperature(P, T):
    """Soften (T>1) or sharpen (T<1) probabilities: p_i proportional to p_i**(1/T)."""
    Q = np.clip(np.asarray(P, float), 1e-15, 1) ** (1.0 / T)
    return Q / Q.sum(1, keepdims=True)


def balance(P, prior):
    """Divide out a class prior and renormalize (the balance_probabilities transform)."""
    Q = np.asarray(P, float) / prior
    return Q / Q.sum(1, keepdims=True)


def best_T(y, P):
    return float(minimize_scalar(lambda T: log_loss(y, temperature(P, T)),
                                 bounds=(0.3, 4.0), method="bounded").x)


def loo_temperature(df):
    """Fit T on every fold but one, apply to the held-out fold; return pooled (y, P, Ts)."""
    ys, Ps, Ts = [], [], []
    for f in df["fold"].unique():
        tr, te = df[df.fold != f], df[df.fold == f]
        T = best_T(tr["outcome"].values, tr[PCOLS].to_numpy())
        ys.append(te["outcome"].values)
        Ps.append(temperature(te[PCOLS].to_numpy(), T))
        Ts.append(T)
    return np.concatenate(ys), np.vstack(Ps), Ts


def reliability(y, P, n_bins=10):
    P = np.asarray(P, float)
    conf, pred = P.max(1), np.array(LABELS)[P.argmax(1)]
    hit = (pred == np.asarray(y)).astype(float)
    edges, rows = np.linspace(0, 1, n_bins + 1), []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append((f"{lo:.1f}-{hi:.1f}", int(m.sum()), conf[m].mean(), hit[m].mean()))
    return pd.DataFrame(rows, columns=["conf_bin", "n", "mean_conf", "emp_acc"])


def main():
    df = pd.read_csv("validation_oof.csv")
    y, P = df["outcome"].values, df[PCOLS].to_numpy()
    print(f"matches: {len(y)} across {df['fold'].nunique()} folds\n")

    Tg = best_T(y, P)
    yL, PL, Ts = loo_temperature(df)
    prior = np.array([(y == lbl).mean() for lbl in LABELS])
    Pbal = balance(temperature(P, Tg), prior)

    print(f"{'method':<28}{'log-loss':>10}{'ECE':>8}")
    print(f"{'raw (T=0.9 default)':<28}{log_loss(y, P):>10.4f}{ece(y, P):>8.3f}")
    print(f"{'temperature (global T)':<28}{log_loss(y, temperature(P, Tg)):>10.4f}"
          f"{ece(y, temperature(P, Tg)):>8.3f}")
    print(f"{'temperature (LOO, honest)':<28}{log_loss(yL, PL):>10.4f}{ece(yL, PL):>8.3f}")
    print(f"{'temperature + balance':<28}{log_loss(y, Pbal):>10.4f}{ece(y, Pbal):>8.3f}")
    print(f"\nglobal T = {Tg:.3f}   per-fold T (LOO) = {[round(t, 2) for t in Ts]}")
    print(f"(T>1 softens; the raw model is overconfident, so T>1 is expected)")

    print("\nreliability, raw:")
    print(reliability(y, P).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nreliability, temperature (global T):")
    print(reliability(y, temperature(P, Tg)).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
