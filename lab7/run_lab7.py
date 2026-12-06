"""Lab 7 experiments: correctness checks and deliverables D1-D8.

Run from the lab7 folder:  python run_lab7.py
CPU, float64, seed 0.  Every sampling run is cached in results/cache/ with
its settings; a rerun reloads any cached run whose settings match and only
recomputes what is missing.  Delete results/cache/ to start over.

Seeding: torch.manual_seed(SEED) is called at the start of every
experiment, so each one is reproducible on its own no matter which others
were loaded from cache.
"""
import json
import math
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from lab3 import load_pgm, gradient_descent, cost as lab3_cost
from lab7 import (COLORS, neighbor_stats, gibbs_sweep_gmrf, gmrf_energy,
                  qggmrf_rho, qggmrf_energy, qggmrf_delta_energy,
                  metropolis_sweep_qggmrf, posterior_energy,
                  gibbs_sweep_posterior, posterior_statistics)

torch.set_default_dtype(torch.float64)
torch.set_num_threads(max(1, os.cpu_count() or 1))

SEED = 0
SIZE = 256
# Module 1
GMRF_SIGMAS = [0.01, 0.05, 0.2]
GMRF_SHOW_SWEEP = 200          # Task 3a
GMRF_SWEEPS = 500              # Task 3b (the first 200 sweeps are the 3a run)
# Module 2
QG_SIGMA_X, QG_P, QG_Q, QG_T = 0.05, 1.2, 2.0, 0.1
PROP_WIDTHS = [0.002, 0.02, 0.2]
QG_SWEEPS = 300
# Module 3
SIGMA_W, SIGMA_X = 0.05, 0.05
NUM_BURN, NUM_KEEP = 100, 400
CHAIN_SWEEPS = 500
MAP_ITERS = 500
# 256 x 256 crop of kodim23: the right parrot's head (contains the Lab 4/5 crop).
CROP_R0, CROP_C0 = 128, 384
CROP_TXT = f"kodim23 rows {CROP_R0}-{CROP_R0 + SIZE - 1}, cols {CROP_C0}-{CROP_C0 + SIZE - 1}"

RES = "results"
CACHE = os.path.join(RES, "cache")
os.makedirs(CACHE, exist_ok=True)

C_BLUE, C_ORANGE, C_AQUA = "#2a78d6", "#eb6834", "#1baf7a"
C_INK, C_MUTED, C_GRID = "#0b0b0b", "#898781", "#e1e0d9"
plt.rcParams.update({
    "axes.edgecolor": C_MUTED, "axes.labelcolor": C_INK,
    "xtick.color": C_MUTED, "ytick.color": C_MUTED,
    "axes.grid": True, "grid.color": C_GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.8, "legend.frameon": False, "font.size": 10,
})

NUMBERS = {}   # everything measured, written to results/numbers.json


class Tee:
    def __init__(self, path):
        self.file = open(path, "w")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def log(msg=""):
    print(msg, flush=True)


def rmse(u, v):
    return torch.sqrt(((u - v) ** 2).mean()).item()


def cached(name, settings, compute):
    """Load results/cache/<name>.pt if its settings match, else compute and save."""
    path = os.path.join(CACHE, f"{name}.pt")
    if os.path.exists(path):
        saved = torch.load(path, weights_only=False)
        if saved.get("settings") == settings:
            log(f"[{name}] reusing cached result ({path})")
            return saved["data"]
        log(f"[{name}] cached settings differ; recomputing")
    t0 = time.perf_counter()
    data = compute()
    data["time_s"] = time.perf_counter() - t0
    torch.save({"settings": settings, "data": data}, path)
    log(f"[{name}] done in {data['time_s']:.1f} s; saved {path}")
    return data


class Progress:
    def __init__(self, tag, total, every=50):
        self.tag, self.total, self.every = tag, total, every
        self.t0 = time.perf_counter()

    def __call__(self, k, extra=""):
        if k % self.every == 0 or k == self.total:
            el = time.perf_counter() - self.t0
            eta = el / k * (self.total - k)
            log(f"  [{self.tag}] sweep {k:4d}/{self.total}  {el:6.1f} s elapsed, "
                f"~{eta:5.1f} s left  {extra}")


def show(ax, img, title, vmin, vmax):
    ax.imshow(img.numpy(), cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)


def save(fig, name):
    path = os.path.join(RES, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"saved {path}")


# ---------------------------------------------------------------------------
# Helpers used only by the checks and the two-color comparison (D9 Q4)
# ---------------------------------------------------------------------------
def precision_matrix(H, W, sigma_w, sigma_x):
    """Dense posterior precision I/sigma_w^2 + B for a tiny H x W image."""
    n = H * W
    eye = torch.eye(n)
    Bx = []
    for k in range(n):
        e = eye[k].reshape(H, W)
        nbr, c = neighbor_stats(e)
        Bx.append(((c * e - nbr) / sigma_x ** 2).flatten())
    B = torch.stack(Bx, 1)
    return eye / sigma_w ** 2 + B


def gibbs_sweep_posterior_2color(x, y, sigma_w, sigma_x):
    """WRONG on purpose: a checkerboard (2-color) version of the posterior sweep."""
    x = x.clone()
    H, W = x.shape
    ii, jj = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    for parity in (0, 1):
        m = (ii + jj) % 2 == parity
        nbr, c = neighbor_stats(x)
        prec = 1 / sigma_w ** 2 + c / sigma_x ** 2
        mu = (y / sigma_w ** 2 + nbr / sigma_x ** 2) / prec
        draw = mu + torch.randn_like(mu) / torch.sqrt(prec)
        x = torch.where(m, draw, x)
    return x


# ---------------------------------------------------------------------------
def run_checks():
    log("\n=== Correctness checks ===")
    out = {}
    torch.manual_seed(SEED)

    # 1. c_s values with the free boundary.
    _, c = neighbor_stats(torch.zeros(6, 7))
    out["c_corner_side_interior"] = [c[0, 0].item(), c[0, 3].item(), c[3, 3].item()]
    log(f"c at corner / side / interior: {out['c_corner_side_interior']}  (expect 5/12, 2/3, 1)")

    # 2. GMRF energy against a brute-force sum over unordered pairs, and Lab 3's prior_cost.
    from lab3 import prior_cost
    x = torch.randn(7, 9)
    brute = 0.0
    H, W = x.shape
    gw = {(0, 1): 1 / 6, (1, 0): 1 / 6, (1, 1): 1 / 12, (1, -1): 1 / 12}
    for i in range(H):
        for j in range(W):
            for (di, dj), g in gw.items():
                if 0 <= i + di < H and 0 <= j + dj < W:
                    brute += g * (x[i, j] - x[i + di, j + dj]).item() ** 2
    brute /= 2 * 0.05 ** 2
    out["gmrf_energy_rel_err_vs_bruteforce"] = abs(gmrf_energy(x, 0.05) - brute) / brute
    out["gmrf_energy_rel_err_vs_lab3"] = abs(gmrf_energy(x, 0.05) - prior_cost(x, 0.05).item()) / brute
    log(f"gmrf_energy vs brute-force pair sum: rel err {out['gmrf_energy_rel_err_vs_bruteforce']:.2e}; "
        f"vs Lab 3 prior_cost: {out['gmrf_energy_rel_err_vs_lab3']:.2e}")

    # 3. qggmrf_delta_energy against direct energy differences, including a corner
    #    pixel, and for a whole color class at once (additivity across a class).
    x = 0.05 * torch.randn(8, 10)
    w = x + 0.03 * torch.randn(8, 10)
    dE = qggmrf_delta_energy(x, w, QG_SIGMA_X, QG_P, QG_Q, QG_T)
    E0 = qggmrf_energy(x, QG_SIGMA_X, QG_P, QG_Q, QG_T)
    worst = 0.0
    for (i, j) in [(0, 0), (0, 4), (3, 5), (7, 9), (4, 0)]:
        xs = x.clone(); xs[i, j] = w[i, j]
        direct = qggmrf_energy(xs, QG_SIGMA_X, QG_P, QG_Q, QG_T) - E0
        worst = max(worst, abs(direct - dE[i, j].item()) / max(abs(direct), 1e-12))
    for a, b in COLORS:
        xs = x.clone(); xs[a::2, b::2] = w[a::2, b::2]
        direct = qggmrf_energy(xs, QG_SIGMA_X, QG_P, QG_Q, QG_T) - E0
        worst = max(worst, abs(direct - dE[a::2, b::2].sum().item()) / abs(direct))
    out["delta_energy_max_rel_err"] = worst
    log(f"qggmrf_delta_energy vs direct energy differences (single pixels and whole "
        f"color classes): max rel err {worst:.2e}")

    # 4. The 4-color Gibbs sampler hits the exact posterior covariance; the
    #    2-color checkerboard does not.  6 x 6 image, many sweeps.
    Hs = Ws = 6
    n_sweeps, n_burn = 40000, 200
    P = precision_matrix(Hs, Ws, SIGMA_W, SIGMA_X)
    Sigma = torch.linalg.inv(P)
    y = 0.5 + 0.1 * torch.randn(Hs, Ws)
    mu_exact = (Sigma @ (y.flatten() / SIGMA_W ** 2)).reshape(Hs, Ws)
    i0, i1 = 2 * Ws + 2, 3 * Ws + 3          # (2,2) and its diagonal neighbor (3,3)
    j1 = 2 * Ws + 3                            # (2,3), a horizontal neighbor
    exact = dict(var=Sigma[i0, i0].item(), cov_diag=Sigma[i0, i1].item(),
                 cov_horiz=Sigma[i0, j1].item())
    out["tiny_exact"] = exact
    for name, sweep in [("4color", gibbs_sweep_posterior), ("2color", gibbs_sweep_posterior_2color)]:
        torch.manual_seed(SEED)
        xk = y.clone()
        samples = torch.empty(n_sweeps, Hs * Ws)
        for k in range(n_burn + n_sweeps):
            xk = sweep(xk, y, SIGMA_W, SIGMA_X)
            if k >= n_burn:
                samples[k - n_burn] = xk.flatten()
        S = torch.cov(samples.T)
        res = dict(var=S[i0, i0].item(), cov_diag=S[i0, i1].item(), cov_horiz=S[i0, j1].item(),
                   cov_max_rel_err=((S - Sigma).abs().max() / Sigma.abs().max()).item(),
                   mean_max_abs_err=(samples.mean(0).reshape(Hs, Ws) - mu_exact).abs().max().item())
        out[f"tiny_{name}"] = res
        log(f"6x6 posterior, {name}: var(2,2) {res['var']:.4e} (exact {exact['var']:.4e}), "
            f"cov diag nbr {res['cov_diag']:.4e} (exact {exact['cov_diag']:.4e}), "
            f"cov horiz nbr {res['cov_horiz']:.4e} (exact {exact['cov_horiz']:.4e}), "
            f"max |cov err|/max cov {res['cov_max_rel_err']:.3f}")

    # 5. Metropolis with p = q = 2 is a GMRF with sigma' = sqrt(2) sigma_x
    #    (rho = Delta^2 / (4 sigma_x^2)).  Compare E[(x_s - x_r)^2] for
    #    horizontal neighbors on an 8 x 8 image against the Gibbs sampler.
    n_sw = 6000
    for name in ["gibbs", "metropolis"]:
        torch.manual_seed(SEED)
        xk = torch.zeros(8, 8)
        acc = []
        for k in range(n_sw + 200):
            if name == "gibbs":
                xk = gibbs_sweep_gmrf(xk, math.sqrt(2) * QG_SIGMA_X)
            else:
                xk, a = metropolis_sweep_qggmrf(xk, QG_SIGMA_X, 2.0, 2.0, QG_T, 0.05)
            if k >= 200:
                acc.append(((xk[:, 1:] - xk[:, :-1]) ** 2).mean().item())
        out[f"pq2_{name}_mean_sq_horiz_diff"] = sum(acc) / len(acc)
    log(f"p=q=2 check, mean (x_s - x_r)^2 over horizontal pairs: Gibbs "
        f"{out['pq2_gibbs_mean_sq_horiz_diff']:.4e}, Metropolis "
        f"{out['pq2_metropolis_mean_sq_horiz_diff']:.4e}")
    return out


# ---------------------------------------------------------------------------
# Module 1
# ---------------------------------------------------------------------------
def gmrf_prior_run(sigma_x):
    def compute():
        log(f"[gmrf sigma_x={sigma_x}] {GMRF_SWEEPS} Gibbs sweeps from x = 0")
        torch.manual_seed(SEED)
        x = torch.zeros(SIZE, SIZE)
        means, stds, energies = [], [], []
        snap = None
        prog = Progress(f"gmrf {sigma_x}", GMRF_SWEEPS, every=100)
        for k in range(1, GMRF_SWEEPS + 1):
            x = gibbs_sweep_gmrf(x, sigma_x)
            means.append(x.mean().item())
            stds.append((x - x.mean()).std(correction=0).item())
            energies.append(gmrf_energy(x, sigma_x))
            if k == GMRF_SHOW_SWEEP:
                snap = x.clone()
            prog(k, f"mean {means[-1]:+.4f}, std {stds[-1]:.4f}")
        return dict(sample200=snap, final=x, means=means, stds=stds, energies=energies)
    return cached(f"gmrf_prior_sx{sigma_x}",
                  dict(seed=SEED, size=SIZE, sigma_x=sigma_x, sweeps=GMRF_SWEEPS,
                       snap=GMRF_SHOW_SWEEP), compute)


def module1():
    log("\n=== Module 1: GMRF prior samples (Gibbs) ===")
    runs = {sx: gmrf_prior_run(sx) for sx in GMRF_SIGMAS}

    # Same seed and x0 = 0 => the sample is exactly linear in sigma_x.
    base = runs[0.05]["sample200"] / 0.05
    scale_err = max((runs[sx]["sample200"] / sx - base).abs().max().item() for sx in GMRF_SIGMAS)
    NUMBERS["gmrf_scale_identity_max_abs_err"] = scale_err
    log(f"max |x(sigma)/sigma - x(0.05)/0.05| over the three runs: {scale_err:.2e}")

    # D1: mean removed (see D2), each with its own min/max gray scale.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    d1 = {}
    for ax, sx in zip(axes, GMRF_SIGMAS):
        s = runs[sx]["sample200"]
        m = s.mean().item()
        z = s - m
        lo, hi = z.min().item(), z.max().item()
        d1[sx] = dict(removed_mean=m, display_min=lo, display_max=hi,
                      std=z.std(correction=0).item(),
                      horiz_diff_std=(s[:, 1:] - s[:, :-1]).std().item())
        show(ax, z, f"σx = {sx}, {GMRF_SHOW_SWEEP} sweeps\nmean {m:+.4f} removed\n"
                    f"gray scale [{lo:+.4f}, {hi:+.4f}]", lo, hi)
    fig.suptitle(f"D1: GMRF prior samples, 256×256, Gibbs from x = 0, seed {SEED}")
    save(fig, "D1_gmrf_prior_samples.png")
    NUMBERS["D1"] = d1
    for sx, v in d1.items():
        log(f"  D1 sigma_x={sx}: removed mean {v['removed_mean']:+.5f}, display range "
            f"[{v['display_min']:+.5f}, {v['display_max']:+.5f}], std {v['std']:.5f}, "
            f"std of horizontal neighbor difference {v['horiz_diff_std']:.5f}")

    # D2: mean and std of x - mean(x) versus sweep, sigma_x = 0.05.
    r = runs[0.05]
    k = list(range(1, GMRF_SWEEPS + 1))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(k, r["means"], color=C_BLUE)
    a1.axhline(0, color=C_MUTED, lw=0.8)
    a1.set_xlabel("sweep"); a1.set_ylabel("mean(x)")
    a1.set_title("Image mean (σx = 0.05)")
    a2.plot(k, r["stds"], color=C_ORANGE)
    a2.set_xlabel("sweep"); a2.set_ylabel("std(x − mean(x))")
    a2.set_title("Standard deviation about the mean (σx = 0.05)")
    for a in (a1, a2):
        a.axvline(GMRF_SHOW_SWEEP, color=C_MUTED, ls="--", lw=0.8)
    fig.suptitle(f"D2: GMRF prior Gibbs sampler, {GMRF_SWEEPS} sweeps from x = 0, seed {SEED} "
                 f"(dashed: sweep {GMRF_SHOW_SWEEP}, the D1 snapshot)")
    save(fig, "D2_mean_std_vs_sweep.png")
    s = torch.tensor(r["stds"]); mn = torch.tensor(r["means"])
    NUMBERS["D2"] = dict(
        mean_at=[{"sweep": i, "mean": mn[i - 1].item()} for i in (50, 100, 200, 300, 400, 500)],
        std_at=[{"sweep": i, "std": s[i - 1].item()} for i in (50, 100, 200, 300, 400, 500)],
        mean_range=[mn.min().item(), mn.max().item()],
        mean_abs_change_last_100=(mn[-1] - mn[-101]).abs().item(),
        std_rel_change_200_to_500=((s[-1] - s[199]) / s[199]).item(),
        std_rel_change_400_to_500=((s[-1] - s[399]) / s[399]).item(),
        std_last100_mean=s[-100:].mean().item(), std_last100_sd=s[-100:].std().item(),
        energy_last100_mean=sum(r["energies"][-100:]) / 100,
        energy_expected_half_N=0.5 * (SIZE * SIZE - 1))
    log(f"  D2: {json.dumps(NUMBERS['D2'])}")
    return runs


# ---------------------------------------------------------------------------
# Module 2
# ---------------------------------------------------------------------------
def qggmrf_run(sigma_prop):
    def compute():
        log(f"[qggmrf sigma_prop={sigma_prop}] {QG_SWEEPS} Metropolis sweeps from x = 0 "
            f"(~0.2 s per sweep)")
        torch.manual_seed(SEED)
        x = torch.zeros(SIZE, SIZE)
        rates, energies, means = [], [], []
        prog = Progress(f"qggmrf {sigma_prop}", QG_SWEEPS, every=25)
        for k in range(1, QG_SWEEPS + 1):
            x, a = metropolis_sweep_qggmrf(x, QG_SIGMA_X, QG_P, QG_Q, QG_T, sigma_prop)
            rates.append(a)
            energies.append(qggmrf_energy(x, QG_SIGMA_X, QG_P, QG_Q, QG_T))
            means.append(x.mean().item())
            prog(k, f"accept {a:.3f}, u(x) {energies[-1]:.1f}")
        return dict(final=x, rates=rates, energies=energies, means=means)
    return cached(f"qggmrf_prop{sigma_prop}",
                  dict(seed=SEED, size=SIZE, sigma_x=QG_SIGMA_X, p=QG_P, q=QG_Q, T=QG_T,
                       sigma_prop=sigma_prop, sweeps=QG_SWEEPS), compute)


def module2(gmrf_runs):
    log("\n=== Module 2: QGGMRF prior samples (Metropolis) ===")
    runs = {sp: qggmrf_run(sp) for sp in PROP_WIDTHS}

    summ = {}
    for sp, r in runs.items():
        e = torch.tensor(r["energies"])
        summ[sp] = dict(accept_mean=sum(r["rates"]) / len(r["rates"]),
                        accept_last100=sum(r["rates"][-100:]) / 100,
                        energy_final=e[-1].item(), energy_last50_mean=e[-50:].mean().item(),
                        energy_at_50=e[49].item(), energy_at_100=e[99].item(),
                        energy_rel_change_last100=((e[-1] - e[-101]) / e[-101]).item(),
                        horiz_diff_std=(r["final"][:, 1:] - r["final"][:, :-1]).std().item())
    # All runs start at x = 0, the minimum of u; the one that has climbed
    # furthest toward the typical-set energy has explored the most.
    best = max(PROP_WIDTHS, key=lambda sp: summ[sp]["energy_last50_mean"])
    NUMBERS["D3_D4"] = dict(per_width=summ, best_sigma_prop=best,
                            rule="largest mean energy over the last 50 sweeps (all runs start at the minimum u = 0)")
    for sp, v in summ.items():
        log(f"  sigma_prop={sp}: {json.dumps(v)}")
    log(f"  best sigma_prop = {best}")

    # D3
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2))
    for ax, sp in zip(axes, PROP_WIDTHS):
        z = runs[sp]["final"] - runs[sp]["final"].mean()
        lo, hi = z.min().item(), z.max().item()
        summ[sp]["display_range"] = [lo, hi]
        show(ax, z, f"σprop = {sp}\ngray scale [{lo:+.4f}, {hi:+.4f}]", lo, hi)
        ax.set_xlabel(f"acceptance rate {summ[sp]['accept_mean']:.3f} (mean of {QG_SWEEPS} sweeps)\n"
                      f"{summ[sp]['accept_last100']:.3f} (last 100 sweeps)", fontsize=9)
    fig.suptitle(f"D3: QGGMRF prior samples after {QG_SWEEPS} Metropolis sweeps from x = 0 "
                 f"(σx = {QG_SIGMA_X}, p = {QG_P}, q = {QG_Q}, T = {QG_T}, seed {SEED}; mean removed)")
    save(fig, "D3_qggmrf_samples.png")

    # D4
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3))
    k = list(range(1, QG_SWEEPS + 1))
    for sp, col in zip(PROP_WIDTHS, [C_BLUE, C_ORANGE, C_AQUA]):
        a1.plot(k, runs[sp]["energies"], color=col, label=f"σprop = {sp}")
        a2.plot(k, runs[sp]["rates"], color=col, label=f"σprop = {sp}")
    a1.set_xlabel("sweep"); a1.set_ylabel("energy u(x), eq. (3)")
    a1.set_title("Energy vs. sweep"); a1.legend()
    a2.set_xlabel("sweep"); a2.set_ylabel("acceptance rate"); a2.set_ylim(0, 1.02)
    a2.set_title("Acceptance rate vs. sweep (supporting)"); a2.legend()
    fig.suptitle(f"D4: QGGMRF Metropolis runs from x = 0, σx = {QG_SIGMA_X}, seed {SEED}")
    save(fig, "D4_energy_vs_sweep.png")

    # D5: GMRF (D1, sigma_x = 0.05) beside QGGMRF (best width).
    g = gmrf_runs[0.05]["sample200"]; q = runs[best]["final"]
    gz, qz = g - g.mean(), q - q.mean()
    dg = (g[:, 1:] - g[:, :-1]).flatten(); dq = (q[:, 1:] - q[:, :-1]).flatten()
    def kurt(d):
        d = d - d.mean()
        return ((d ** 4).mean() / (d ** 2).mean() ** 2).item()
    d5 = dict(gmrf_range=[gz.min().item(), gz.max().item()],
              qggmrf_range=[qz.min().item(), qz.max().item()],
              gmrf_std=gz.std().item(), qggmrf_std=qz.std().item(),
              gmrf_diff_std=dg.std().item(), qggmrf_diff_std=dq.std().item(),
              gmrf_diff_kurtosis=kurt(dg), qggmrf_diff_kurtosis=kurt(dq),
              gmrf_frac_diff_gt_3std=(dg.abs() > 3 * dg.std()).double().mean().item(),
              qggmrf_frac_diff_gt_3std=(dq.abs() > 3 * dq.std()).double().mean().item(),
              qggmrf_sigma_prop=best)
    NUMBERS["D5"] = d5
    log(f"  D5: {json.dumps(d5)}")
    fig = plt.figure(figsize=(14, 4.8))
    ax1 = fig.add_subplot(1, 3, 1); ax2 = fig.add_subplot(1, 3, 2); ax3 = fig.add_subplot(1, 3, 3)
    show(ax1, gz, f"GMRF, Gibbs, {GMRF_SHOW_SWEEP} sweeps (D1)\n"
                  f"gray scale [{d5['gmrf_range'][0]:+.3f}, {d5['gmrf_range'][1]:+.3f}]", *d5["gmrf_range"])
    show(ax2, qz, f"QGGMRF, Metropolis σprop = {best}, {QG_SWEEPS} sweeps\n"
                  f"gray scale [{d5['qggmrf_range'][0]:+.3f}, {d5['qggmrf_range'][1]:+.3f}]", *d5["qggmrf_range"])
    bins = torch.linspace(-6, 6, 121)
    for d, col, lab in [(dg, C_BLUE, "GMRF"), (dq, C_ORANGE, "QGGMRF")]:
        ax3.hist((d / d.std()).numpy(), bins=bins.numpy(), density=True, histtype="step",
                 color=col, lw=1.6, label=f"{lab} (kurtosis {kurt(d):.1f})")
    ax3.set_yscale("log"); ax3.set_xlabel("horizontal neighbor difference / its std")
    ax3.set_ylabel("density (log)"); ax3.set_title("Neighbor differences"); ax3.legend(fontsize=8)
    fig.suptitle(f"D5: GMRF vs. QGGMRF prior samples, σx = 0.05, mean removed, seed {SEED}")
    save(fig, "D5_gmrf_vs_qggmrf.png")
    return runs


# ---------------------------------------------------------------------------
# Module 3
# ---------------------------------------------------------------------------
def make_data():
    x_full = load_pgm("kodim23.pgm")
    x = x_full[CROP_R0:CROP_R0 + SIZE, CROP_C0:CROP_C0 + SIZE].clone()
    torch.manual_seed(SEED)
    y = x + SIGMA_W * torch.randn(SIZE, SIZE)   # not clipped
    return x, y


def exact_std_pattern():
    """Exact posterior std for interior / side / corner pixels.

    The posterior covariance (I/sigma_w^2 + B)^-1 does not depend on y, and
    its correlation length is a couple of pixels, so a 40 x 40 lattice gives
    the 256 x 256 values to many digits.
    """
    n = 40
    S = torch.linalg.inv(precision_matrix(n, n, SIGMA_W, SIGMA_X))
    sd = torch.sqrt(torch.diagonal(S)).reshape(n, n)
    return dict(interior=sd[n // 2, n // 2].item(), side=sd[0, n // 2].item(),
                corner=sd[0, 0].item(), one_in_side=sd[1, n // 2].item(),
                one_in_corner=sd[1, 1].item())


def module3():
    log("\n=== Module 3: posterior sampling (Gibbs) ===")
    x, y = make_data()
    N = x.numel()
    settings = dict(seed=SEED, crop=[CROP_R0, CROP_C0, SIZE], sigma_w=SIGMA_W, sigma_x=SIGMA_X)

    def compute_7a():
        log(f"[posterior 7a] {NUM_BURN} burn-in + {NUM_KEEP} kept sweeps from x = y")
        torch.manual_seed(SEED)
        _ = torch.randn(SIZE, SIZE)        # the noise draw of make_data, same stream position
        t0 = time.perf_counter()
        mean, std, eh = posterior_statistics(y, SIGMA_W, SIGMA_X, NUM_BURN, NUM_KEEP)
        log(f"  [posterior 7a] {NUM_BURN + NUM_KEEP} sweeps in {time.perf_counter() - t0:.1f} s")
        return dict(mean=mean, std=std, energy=eh)
    r7 = cached("posterior_7a", dict(settings, burn=NUM_BURN, keep=NUM_KEEP), compute_7a)

    def compute_8a():
        # Same stream position as 7a, so the chain from x = y repeats the 7a
        # chain exactly; its last state is the single sample shown in D6.
        torch.manual_seed(SEED)
        _ = torch.randn(SIZE, SIZE)
        out = {}
        for start in ["y", "zero"]:
            xk = y.clone() if start == "y" else torch.zeros_like(y)
            e, m = [], []
            prog = Progress(f"posterior from x={start}", CHAIN_SWEEPS, every=100)
            for k in range(1, CHAIN_SWEEPS + 1):
                xk = gibbs_sweep_posterior(xk, y, SIGMA_W, SIGMA_X)
                e.append(posterior_energy(xk, y, SIGMA_W, SIGMA_X))
                m.append(xk.mean().item())
                prog(k, f"u(x) {e[-1]:.1f}")
            out[start] = dict(energy=e, means=m, final=xk)
        return out
    r8 = cached("posterior_8a", dict(settings, sweeps=CHAIN_SWEEPS), compute_8a)

    def compute_map():
        a = torch.ones(1, 1)
        x_map, hist = gradient_descent(y, a, SIGMA_W, SIGMA_X, MAP_ITERS)
        return dict(x_map=x_map, cost=hist)
    rm = cached("map_lab3", dict(settings, iters=MAP_ITERS), compute_map)

    same_chain = max(abs(a - b) for a, b in zip(r7["energy"], r8["y"]["energy"]))
    sample = r8["y"]["final"]
    x_map, post_mean, post_std = rm["x_map"], r7["mean"], r7["std"]
    u_map = posterior_energy(x_map, y, SIGMA_W, SIGMA_X)

    d6 = dict(rmse_noisy=rmse(y, x), rmse_sample=rmse(sample, x),
              rmse_posterior_mean=rmse(post_mean, x), rmse_map=rmse(x_map, x),
              rmse_map_vs_posterior_mean=rmse(x_map, post_mean),
              mean_posterior_variance=(post_std ** 2).mean().item(),
              predicted_rmse_sample=math.sqrt(rmse(x_map, x) ** 2 + (post_std ** 2).mean().item()),
              horiz_diff_std=dict(clean=(x[:, 1:] - x[:, :-1]).std().item(),
                                  sample=(sample[:, 1:] - sample[:, :-1]).std().item(),
                                  posterior_mean=(post_mean[:, 1:] - post_mean[:, :-1]).std().item(),
                                  map=(x_map[:, 1:] - x_map[:, :-1]).std().item()),
              energy=dict(sample=posterior_energy(sample, y, SIGMA_W, SIGMA_X),
                          posterior_mean=posterior_energy(post_mean, y, SIGMA_W, SIGMA_X), map=u_map),
              map_cost_lab3_first_last=[rm["cost"][0], rm["cost"][-1]],
              map_rel_cost_change_last_iter=abs(rm["cost"][-1] - rm["cost"][-2]) / rm["cost"][-1],
              chain_7a_equals_chain_8a_from_y_max_energy_diff=same_chain)
    NUMBERS["D6"] = d6
    log(f"  D6: {json.dumps(d6, indent=1)}")

    fig, axes = plt.subplots(1, 5, figsize=(19, 4.6))
    panels = [("clean x (crop)", x, None), ("noisy y", y, d6["rmse_noisy"]),
              (f"one posterior sample\n(sweep {CHAIN_SWEEPS})", sample, d6["rmse_sample"]),
              (f"posterior mean\n({NUM_KEEP} kept sweeps)", post_mean, d6["rmse_posterior_mean"]),
              (f"MAP (Lab 3 GD, {MAP_ITERS} it.)", x_map, d6["rmse_map"])]
    for ax, (t, img, e) in zip(axes, panels):
        show(ax, img, t + (f"\nRMSE {e:.4f}" if e is not None else "\n"), 0, 1)
    fig.suptitle(f"D6: denoising, {CROP_TXT}, σw = σx = 0.05, seed {SEED}; gray scale [0, 1] "
                 f"(values outside are clipped for display only)")
    save(fig, "D6_denoising_images.png")
    with open(os.path.join(RES, "D6_rmse.csv"), "w") as f:
        f.write("image,rmse_vs_clean\n")
        for k_ in ["noisy", "sample", "posterior_mean", "map"]:
            f.write(f"{k_},{d6['rmse_' + k_]:.6f}\n")
    log(f"saved {RES}/D6_rmse.csv")

    # D7
    ex = exact_std_pattern()
    sd = post_std
    interior = sd[2:-2, 2:-2]
    d7 = dict(exact=ex, mc_min=sd.min().item(), mc_max=sd.max().item(),
              mc_interior_mean=interior.mean().item(),
              mc_interior_rel_sd=(interior.std() / interior.mean()).item(),
              mc_side_mean=torch.cat([sd[0, 2:-2], sd[-1, 2:-2], sd[2:-2, 0], sd[2:-2, -1]]).mean().item(),
              mc_corner_mean=torch.stack([sd[0, 0], sd[0, -1], sd[-1, 0], sd[-1, -1]]).mean().item(),
              corr_std_with_abs_gradient_interior=None)
    gm = torch.sqrt((x[1:-1, 2:] - x[1:-1, :-2]) ** 2 + (x[2:, 1:-1] - x[:-2, 1:-1]) ** 2)
    v1 = sd[1:-1, 1:-1].flatten(); v2 = gm.flatten()
    d7["corr_std_with_abs_gradient_interior"] = torch.corrcoef(torch.stack([v1, v2]))[0, 1].item()
    lo, hi = sd.min().item(), sd.max().item()
    d7["display_range"] = [lo, hi]
    NUMBERS["D7"] = d7
    log(f"  D7: {json.dumps(d7, indent=1)}")

    fig, (a1, a0, a2) = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    a0.imshow(sd[:24, :24].numpy(), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    a0.set_xticks([]); a0.set_yticks([]); a0.grid(False)
    a0.set_title(f"zoom: top-left 24×24 corner, same gray scale\n(border row/column are brighter)", fontsize=9)
    im = a1.imshow(sd.numpy(), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    a1.set_xticks([]); a1.set_yticks([]); a1.grid(False)
    a1.set_title(f"Pixelwise posterior std ({NUM_KEEP} kept sweeps)\n"
                 f"gray scale [{lo:.4f}, {hi:.4f}] (min to max)", fontsize=9)
    fig.colorbar(im, ax=a1, fraction=0.046)
    # Profile: std averaged by distance from the nearest image border.
    H = SIZE
    ii, jj = torch.meshgrid(torch.arange(H), torch.arange(H), indexing="ij")
    dist = torch.minimum(torch.minimum(ii, jj), torch.minimum(H - 1 - ii, H - 1 - jj))
    ds = list(range(0, 8))
    prof = [sd[dist == d].mean().item() for d in ds]
    a2.plot(ds, prof, "o-", color=C_BLUE, label="Monte Carlo std, mean over ring")
    a2.axhline(ex["interior"], color=C_ORANGE, ls="--", label=f"exact interior std {ex['interior']:.4f}")
    a2.axhline(ex["side"], color=C_AQUA, ls=":", label=f"exact side-pixel std {ex['side']:.4f}")
    a2.plot([0], [ex["corner"]], "s", color=C_INK, label=f"exact corner std {ex['corner']:.4f}")
    a2.plot([0], [d7["mc_corner_mean"]], "x", color=C_INK, ms=9, label=f"MC corner mean {d7['mc_corner_mean']:.4f}")
    a2.set_xlabel("distance from the image border (pixels)"); a2.set_ylabel("posterior std")
    a2.set_title("Std vs. distance from border, with exact values"); a2.legend(fontsize=8)
    fig.suptitle(f"D7: posterior uncertainty, {CROP_TXT}, σw = σx = 0.05, seed {SEED}")
    save(fig, "D7_posterior_std.png")

    # D8
    ey = torch.tensor(r8["y"]["energy"]); e0 = torch.tensor(r8["zero"]["energy"])
    tail = torch.cat([ey[250:], e0[250:]])
    tail_sd = tail.std().item()
    stat_mean = tail.mean().item()
    diff = (ey - e0).abs()
    # A chain has "settled" at sweep k if every energy from k on stays within
    # +-4 stationary sd of the stationary mean (pure fluctuations exceed that
    # with probability ~6e-5 per sweep).  Both settled => indistinguishable.
    band = 4 * tail_sd
    def settle(e):
        idx = ((e - stat_mean).abs() > band).nonzero().flatten()
        return int(idx[-1].item()) + 2 if idx.numel() else 1
    k_agree = max(settle(ey), settle(e0))
    d8 = dict(energy_start_y_sweep1=ey[0].item(), energy_start_zero_sweep1=e0[0].item(),
              stationary_energy_mean=stat_mean, stationary_energy_sd=tail_sd,
              expected_stationary_energy=u_map + N / 2, u_map=u_map,
              energy_kept_7a_mean=sum(r7["energy"][NUM_BURN:]) / NUM_KEEP,
              settle_band_4sd=band, both_settled_from_sweep=k_agree,
              settle_from_y=settle(ey), settle_from_zero=settle(e0),
              diff_at=[{"sweep": s_, "abs_diff": diff[s_ - 1].item()} for s_ in (1, 2, 5, 10, 20, 50, 100)])
    NUMBERS["D8"] = d8
    log(f"  D8: {json.dumps(d8, indent=1)}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
    k = list(range(1, CHAIN_SWEEPS + 1))
    for a in (a1, a2):
        a.plot(k, ey.numpy(), color=C_BLUE, label="start x = y")
        a.plot(k, e0.numpy(), color=C_ORANGE, label="start x = 0")
        a.axvline(NUM_BURN, color=C_MUTED, ls="--", lw=0.9, label=f"burn-in = {NUM_BURN}")
        a.set_xlabel("sweep"); a.set_ylabel("energy u(x), eq. (8)")
    a1.set_yscale("log"); a1.set_title("Full range (log scale)"); a1.legend()
    a2.set_xlim(0, CHAIN_SWEEPS); a2.set_ylim(stat_mean - 6 * tail_sd, stat_mean + 8 * tail_sd)
    a2.axhline(d8["expected_stationary_energy"], color=C_INK, lw=0.8, ls=":",
               label=f"theory u(x_MAP) + N/2 = {d8['expected_stationary_energy']:.0f}")
    a2.set_title("Zoom on the stationary level (linear)"); a2.legend(fontsize=8)
    fig.suptitle(f"D8: posterior Gibbs sampler from two starting points, {CROP_TXT}, seed {SEED}")
    save(fig, "D8_energy_two_starts.png")

    # Supporting: image mean, prior vs posterior (Step 7 remark).
    return x, y, r8


def mean_comparison(gmrf_runs, r8):
    fig, ax = plt.subplots(figsize=(7, 4))
    k = list(range(1, GMRF_SWEEPS + 1))
    g = torch.tensor(gmrf_runs[0.05]["means"])
    ax.plot(k, (g - g[-1]).numpy(), color=C_BLUE, label="GMRF prior, σx = 0.05 (D2), minus final value")
    p_ = torch.tensor(r8["y"]["means"])
    ax.plot(list(range(1, CHAIN_SWEEPS + 1)), (p_ - p_[-1]).numpy(), color=C_ORANGE,
            label="posterior, start x = y, minus final value")
    ax.set_xlabel("sweep"); ax.set_ylabel("mean(x) − final mean(x)")
    ax.set_title("Supporting: image mean wanders in the prior, not in the posterior")
    ax.legend(fontsize=8)
    save(fig, "S1_mean_prior_vs_posterior.png")
    NUMBERS["S1"] = dict(prior_mean_range=(g.max() - g.min()).item(),
                         posterior_mean_range_after_burnin=(p_[NUM_BURN:].max() - p_[NUM_BURN:].min()).item())


def two_color_full(y):
    """D9 Q4 evidence on the real problem: stationary energy, 4-color vs. 2-color."""
    def compute():
        out = {}
        for name, sweep in [("4color", gibbs_sweep_posterior), ("2color", gibbs_sweep_posterior_2color)]:
            torch.manual_seed(SEED)
            _ = torch.randn(SIZE, SIZE)
            xk = y.clone()
            e, dd = [], []
            prog = Progress(f"posterior {name}", CHAIN_SWEEPS, every=100)
            for k in range(1, CHAIN_SWEEPS + 1):
                xk = sweep(xk, y, SIGMA_W, SIGMA_X)
                e.append(posterior_energy(xk, y, SIGMA_W, SIGMA_X))
                dd.append(((xk[1:, 1:] - xk[:-1, :-1]) ** 2).mean().item())
                prog(k)
            out[name] = dict(energy=e, diag_sq=dd)
        return out
    return cached("posterior_2color", dict(seed=SEED, crop=[CROP_R0, CROP_C0, SIZE],
                                           sigma_w=SIGMA_W, sigma_x=SIGMA_X, sweeps=CHAIN_SWEEPS), compute)


def main():
    sys.stdout = Tee(os.path.join(RES, "run_log.txt"))
    log(f"Lab 7 run: seed {SEED}, device cpu, dtype {torch.get_default_dtype()}, "
        f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    t0 = time.perf_counter()
    NUMBERS["setup"] = dict(seed=SEED, device="cpu", dtype="float64", size=SIZE, crop=CROP_TXT,
                            colors="4 classes by (row % 2, col % 2); free (zero-padded) boundary")
    NUMBERS["checks"] = cached("checks", dict(seed=SEED, v=2), run_checks)
    gmrf_runs = module1()
    module2(gmrf_runs)
    x, y, r8 = module3()
    mean_comparison(gmrf_runs, r8)

    r2 = two_color_full(y)
    e2 = torch.tensor(r2["2color"]["energy"][250:])
    e4 = torch.tensor(r2["4color"]["energy"][250:])
    NUMBERS["D9_two_color"] = dict(
        stationary_energy_4color=e4.mean().item(), stationary_energy_2color=e2.mean().item(),
        expected=NUMBERS["D8"]["expected_stationary_energy"],
        mean_sq_diag_diff_4color=sum(r2["4color"]["diag_sq"][250:]) / 250,
        mean_sq_diag_diff_2color=sum(r2["2color"]["diag_sq"][250:]) / 250)
    log(f"  two-color comparison: {json.dumps(NUMBERS['D9_two_color'])}")

    with open(os.path.join(RES, "numbers.json"), "w") as f:
        json.dump(NUMBERS, f, indent=2, default=float)
    log(f"\nsaved {RES}/numbers.json; total time {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
