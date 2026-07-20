"""Follow-up: knockout-specific draw calibration on 90-MINUTE labels, evaluated honestly
(leave-one-tournament-out). The shipped model's mean p_draw is ~0.27 but the true 90-minute
knockout draw rate is ~0.37, so it under-predicts draws. Earlier calibration was null, but that was
on ET labels (lower draw rate); on 90-minute labels there is a real gap to close.

Base = shipped V1 out-of-fold predictions (exp_relabel_oof.csv). Several calibration families, each
with its single parameter chosen by LOTO (fit on the other tournaments, applied to the held-out one)
so the reported number is unbiased. In-sample-best is shown as the optimistic ceiling.

    uv run python exp_kocalib.py
"""
import numpy as np
import pandas as pd

LAB = ["home_win", "draw", "away_win"]
PC = ["p_home_win", "p_draw", "p_away_win"]


def ll(P, y):
    return -np.log(np.clip(P[np.arange(len(P)), y], 1e-15, 1))


def wmean(x, w):
    return float(np.average(x, weights=w))


# calibration families, each param -> transformed probabilities (rows renormalized)
def temp(P, T):
    Q = np.clip(P, 1e-15, 1) ** (1.0 / T)
    return Q / Q.sum(1, keepdims=True)


def draw_add(P, d):
    Q = P.copy(); Q[:, 1] = np.clip(Q[:, 1] + d, 1e-6, None)
    return Q / Q.sum(1, keepdims=True)


def draw_mult(P, b):
    Q = P.copy(); Q[:, 1] = Q[:, 1] * np.exp(b)
    return Q / Q.sum(1, keepdims=True)


def main():
    oof = pd.read_csv("exp_relabel_oof.csv")
    P = oof[PC].to_numpy(float); P = P / P.sum(1, keepdims=True)
    y = oof["outcome"].map(LAB.index).to_numpy()
    w = oof["weight"].to_numpy()
    inst = oof["instance"].to_numpy()
    insts = np.unique(inst)

    base = wmean(ll(P, y), w)
    draw_rate = wmean((y == 1).astype(float), w)
    print(f"games {len(oof)} | tournaments {len(insts)}")
    print(f"actual 90-min draw rate (weighted): {draw_rate:.3f} | model mean p_draw: {wmean(P[:,1],w):.3f}")
    print(f"uncalibrated V1 log-loss: {base:.4f}\n")

    def evaluate(name, tf, grid, r_needed=False):
        # in-sample best (optimistic ceiling)
        gl = [(wmean(ll(tf(P, g), y), w), g) for g in grid]
        in_best, in_g = min(gl)
        # honest leave-one-tournament-out
        H, HW, picks = [], [], []
        for hi in insts:
            dev, ho = inst != hi, inst == hi
            bg = min(grid, key=lambda g: wmean(ll(tf(P[dev], g), y[dev]), w[dev]))
            picks.append(bg)
            H.append(ll(tf(P[ho], bg), y[ho])); HW.append(w[ho])
        loto = wmean(np.concatenate(H), np.concatenate(HW))
        pk = f"{np.median(picks):+.3f}"
        print(f"  {name:<16} LOTO {loto:.4f} ({loto-base:+.4f})   in-sample {in_best:.4f} (@{in_g:+.3f})   median param {pk}")
        return loto

    print("=== calibration families (LOTO = honest, in-sample = overfit ceiling) ===")
    evaluate("temperature", temp, np.linspace(0.70, 1.60, 46))
    evaluate("draw_add", draw_add, np.linspace(0.00, 0.20, 41))
    evaluate("draw_mult", draw_mult, np.linspace(0.00, 0.80, 41))

    # blend toward the (dev-set) knockout base rate
    def blend_loto():
        grid = np.linspace(0.0, 0.6, 31)
        H, HW, picks = [], [], []
        for hi in insts:
            dev, ho = inst != hi, inst == hi
            onehot = np.zeros((3,));
            r = np.array([wmean((y[dev] == k).astype(float), w[dev]) for k in range(3)])
            bg = min(grid, key=lambda a: wmean(ll((1-a)*P[dev]+a*r, y[dev]), w[dev]))
            picks.append(bg)
            H.append(ll((1-bg)*P[ho]+bg*r, y[ho])); HW.append(w[ho])
        loto = wmean(np.concatenate(H), np.concatenate(HW))
        print(f"  {'blend_baserate':<16} LOTO {loto:.4f} ({loto-base:+.4f})   median alpha {np.median(picks):+.3f}")
    blend_loto()

    print("\n=== per-round: actual draw rate vs mean p_draw ===")
    for rnd in ["R16", "QF", "SF", "third_place", "final"]:
        m = oof["round"].to_numpy() == rnd
        if m.sum():
            print(f"  {rnd:<12} n={int(m.sum()):>3}  actual {wmean((y[m]==1).astype(float), w[m]):.3f}  pred {wmean(P[m,1], w[m]):.3f}")


if __name__ == "__main__":
    main()
