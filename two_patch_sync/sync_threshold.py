"""Synchrony threshold in a two-patch Hastings-Powell food chain.

Model: three-level food chain (plant x, consumer y, predator z) in each of two
patches (Hastings & Powell 1991, Ecology 72:896). Consumers and predators
disperse between patches at rate D; plants do not.

    x' = x(1 - x) - f1(x) y
    y' = f1(x) y - f2(y) z - d1 y + D (y_other - y)
    z' = f2(y) z - d2 z      + D (z_other - z)
    f1 = a1 x / (1 + b1 x),  f2 = a2 y / (1 + b2 y)

Two things are computed:

1. The transverse Lyapunov exponent of the synchronous state. Writing the
   difference between patches as delta, its linearised dynamics are
       delta' = [J(s(t)) - 2 D Gamma] delta,   Gamma = diag(0, 1, 1),
   where s(t) is the single-patch trajectory and J its Jacobian.
   lambda_perp(D) < 0 means synchrony is locally stable.
   lambda_perp(0) equals the largest Lyapunov exponent of one patch.

2. A direct check: the fraction of time the two patches are nearly
   synchronous (relative predator difference < 1 %) from random starts.

Usage: python sync_threshold.py [output_dir] [--plot-only]
Writes lyapunov_perp.csv, time_in_sync.csv and fig_sync_threshold.png.
"""
import sys
from pathlib import Path

import numpy as np

A1, A2, B2, D1, D2 = 5.0, 0.1, 2.0, 0.4, 0.01
GAMMA = np.array([0.0, 1.0, 1.0])


def f_single(s, b1):
    """Right-hand side of one patch; s has shape (..., 3)."""
    x, y, z = s[..., 0], s[..., 1], s[..., 2]
    f1 = A1 * x / (1 + b1 * x)
    f2 = A2 * y / (1 + B2 * y)
    return np.stack([x * (1 - x) - f1 * y,
                     f1 * y - f2 * z - D1 * y,
                     f2 * z - D2 * z], axis=-1)


def jac_times(s, b1, v):
    """J(s) @ v for one patch; s (nb, 3), v (nb, nD, 3)."""
    x, y, z = s[:, 0], s[:, 1], s[:, 2]
    f1 = A1 * x / (1 + b1 * x)
    df1 = A1 / (1 + b1 * x) ** 2
    f2 = A2 * y / (1 + B2 * y)
    df2 = A2 / (1 + B2 * y) ** 2
    J = np.zeros((len(x), 3, 3))
    J[:, 0, 0] = 1 - 2 * x - df1 * y
    J[:, 0, 1] = -f1
    J[:, 1, 0] = df1 * y
    J[:, 1, 1] = f1 - df2 * z - D1
    J[:, 1, 2] = -f2
    J[:, 2, 1] = df2 * z
    J[:, 2, 2] = f2 - D2
    return np.einsum("bij,bdj->bdi", J, v)


def transverse_lyapunov(b1_values, D_values, dt=0.02, transient=4000.0,
                        T=40000.0, renorm=1.0, seed=0):
    """lambda_perp for every (b1, D) pair, shape (len(b1), len(D))."""
    rng = np.random.default_rng(seed)
    b1 = np.asarray(b1_values, float)
    D = np.asarray(D_values, float)
    s = np.column_stack([np.full(len(b1), 0.8), np.full(len(b1), 0.2),
                         np.full(len(b1), 9.0)])
    for _ in range(int(transient / dt)):          # settle onto the attractor
        k1 = f_single(s, b1)
        k2 = f_single(s + dt / 2 * k1, b1)
        k3 = f_single(s + dt / 2 * k2, b1)
        k4 = f_single(s + dt * k3, b1)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    v = rng.normal(size=(len(b1), len(D), 3))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    damp = 2 * D[None, :, None] * GAMMA[None, None, :]

    def g(state, vec):
        return jac_times(state, b1, vec) - damp * vec

    log_sum = np.zeros((len(b1), len(D)))
    steps_per = int(round(renorm / dt))
    for _ in range(int(T / renorm)):
        for _ in range(steps_per):
            k1 = f_single(s, b1);               l1 = g(s, v)
            s2 = s + dt / 2 * k1;               k2 = f_single(s2, b1); l2 = g(s2, v + dt / 2 * l1)
            s3 = s + dt / 2 * k2;               k3 = f_single(s3, b1); l3 = g(s3, v + dt / 2 * l2)
            s4 = s + dt * k3;                   k4 = f_single(s4, b1); l4 = g(s4, v + dt * l3)
            s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            v = v + dt / 6 * (l1 + 2 * l2 + 2 * l3 + l4)
        n = np.linalg.norm(v, axis=-1)
        log_sum += np.log(n)
        v /= n[..., None]
    return log_sum / T


def two_patch_rhs(S, b1, D):
    """S has shape (runs, 6): patch 1 (x, y, z), patch 2 (x, y, z)."""
    out = np.concatenate([f_single(S[:, :3], b1), f_single(S[:, 3:], b1)], axis=1)
    for k in (1, 2):
        diff = S[:, 3 + k] - S[:, k]
        out[:, k] += D * diff
        out[:, 3 + k] -= D * diff
    return out


def time_in_sync(b1, D_values, n_starts=6, dt=0.05, transient=7000.0,
                 record=3000.0, tol=0.01, seed=3):
    """Fraction of recorded time with |z1 - z2| / mean(z) < tol, per run."""
    rng = np.random.default_rng(seed)
    D = np.repeat(np.asarray(D_values, float), n_starts)
    n = len(D)
    S = np.column_stack([rng.uniform(0.05, 1, n), rng.uniform(0.01, 0.5, n),
                         rng.uniform(0.5, 15, n), rng.uniform(0.05, 1, n),
                         rng.uniform(0.01, 0.5, n), rng.uniform(0.5, 15, n)])

    def step(S):
        k1 = two_patch_rhs(S, b1, D)
        k2 = two_patch_rhs(S + dt / 2 * k1, b1, D)
        k3 = two_patch_rhs(S + dt / 2 * k2, b1, D)
        k4 = two_patch_rhs(S + dt * k3, b1, D)
        return np.maximum(S + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 0)

    for _ in range(int(transient / dt)):
        S = step(S)
    z1, z2 = [], []
    for i in range(int(record / dt)):
        S = step(S)
        if i % 10 == 0:
            z1.append(S[:, 2].copy())
            z2.append(S[:, 5].copy())
    z1, z2 = np.array(z1), np.array(z2)
    rel = np.abs(z1 - z2) / ((z1 + z2) / 2)
    return D, (rel < tol).mean(axis=0)


def main(out_dir="."):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    b1_vals = [2.0, 2.2, 2.5, 2.8, 3.0, 4.0, 5.0]
    D_vals = np.round(np.arange(0, 0.0301, 0.001), 4)
    lam = transverse_lyapunov(b1_vals, D_vals)
    with open(out / "lyapunov_perp.csv", "w") as fh:
        fh.write("b1,D,lambda_perp\n")
        for i, b in enumerate(b1_vals):
            for j, d in enumerate(D_vals):
                fh.write(f"{b},{d},{lam[i, j]:.6f}\n")
    crit = {}
    for i, b in enumerate(b1_vals):
        neg = np.where(lam[i] < 0)[0]
        crit[b] = D_vals[neg[0]] if len(neg) else np.nan
        print(f"b1 = {b}: lambda_perp(0) = {lam[i, 0]:+.5f}, "
              f"first D with lambda_perp < 0: {crit[b]}")

    D_sync = [0.0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.008, 0.01, 0.02]
    rows = []
    for b in (2.2, 3.0):
        Dr, frac = time_in_sync(b, D_sync)
        rows += [(b, d, f) for d, f in zip(Dr, frac)]
    with open(out / "time_in_sync.csv", "w") as fh:
        fh.write("b1,D,fraction_of_time_in_sync\n")
        for b, d, f in rows:
            fh.write(f"{b},{d},{f:.4f}\n")
    return plot(out), crit


def plot(out_dir="."):
    """Draw fig_sync_threshold.png from the two CSV files."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    L = np.genfromtxt(out / "lyapunov_perp.csv", delimiter=",", names=True)
    b1_vals = sorted(set(L["b1"].tolist()))
    D_vals = np.array(sorted(set(L["D"].tolist())))
    lam = np.array([[L["lambda_perp"][(L["b1"] == b) & (L["D"] == d)][0] for d in D_vals] for b in b1_vals])
    T = np.genfromtxt(out / "time_in_sync.csv", delimiter=",", names=True)
    rows = np.column_stack([T["b1"], T["D"], T["fraction_of_time_in_sync"]])

    # Methods:
    # 1. Two-patch Hastings-Powell food chain; consumers and predators disperse at rate D, plants do not.
    # 2. Panel a: transverse Lyapunov exponent of the synchronous state, from the variational
    #    equation delta' = [J(s(t)) - 2D diag(0,1,1)] delta along a 40,000-time-unit single-patch trajectory.
    # 3. Panel b: fraction of 3,000 time units (after a 7,000-unit transient) in which the two
    #    predator densities differ by less than 1 %, from 6 random starts per D.
    # 4. Points are the mean over starts; bars span the lowest to highest start.
    colors = {2.2: "#7a7a7a", 3.0: "#c0392b", 5.0: "#2c6fbb"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    for bb in (2.2, 3.0, 5.0):
        i = b1_vals.index(bb)
        a.plot(D_vals, lam[i], marker="o", ms=2.5, lw=1.2, color=colors[bb])
        off = {2.2: 0.0, 3.0: -0.003, 5.0: 0.003}[bb]
        a.text(D_vals[-1] + 0.0006, lam[i, -1] + off, f"b1 = {bb}", color=colors[bb],
               va="center", fontsize=8)
    a.axhline(0, color="0.4", lw=0.8, ls="--")
    a.set_xlabel("Dispersal rate D")
    a.set_ylabel("Transverse Lyapunov exponent")
    a.set_title("Synchrony becomes stable above D ≈ 0.004", loc="left", fontsize=9)
    a.set_xlim(-0.001, 0.037)
    a.set_xticks([0, 0.01, 0.02, 0.03])
    for bb in (2.2, 3.0):
        m = rows[:, 0] == bb
        Dm = np.unique(rows[m, 1])
        mean = [rows[m & (rows[:, 1] == d), 2].mean() for d in Dm]
        lo = [rows[m & (rows[:, 1] == d), 2].min() for d in Dm]
        hi = [rows[m & (rows[:, 1] == d), 2].max() for d in Dm]
        b.errorbar(Dm, mean, yerr=[np.subtract(mean, lo), np.subtract(hi, mean)],
                   marker="o", ms=3, lw=1.2, capsize=2, color=colors[bb],
                   label=f"b1 = {bb}")
    b.set_xlabel("Dispersal rate D")
    b.set_ylabel("Fraction of time in sync")
    b.set_title("Weak dispersal: patches slip in and out of sync", loc="left", fontsize=9)
    b.set_ylim(-0.04, 1.06)
    b.set_xticks([0, 0.005, 0.01, 0.015, 0.02])
    b.legend(frameon=False, fontsize=8, loc="lower right")
    for ax, letter in ((a, "a"), (b, "b")):
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(out / "fig_sync_threshold.png", dpi=300)
    return fig


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    target = args[0] if args else "."
    if "--plot-only" in sys.argv:
        plot(target)
    else:
        main(target)
