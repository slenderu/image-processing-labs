"""Lab 6 experiments: data (D1), checks (D4), M = 3 fit (D5-D7), random
starts (D8-D9), order estimation by merging (D11-D12), Step 11 comparison.

Run with the labs conda environment:   python run_lab6.py
The data set is generated once (results/data/step4_data.npz) and reused.
Completed EM runs are cached in results/runs/ and reused on a rerun, unless
lab6.py has changed since they were computed.  A readable log of every run
is written to results/output_log.txt.  The true labels are used only for
D1, the m_step check, D6/D7 matching and D7 disagreement, never for fitting.
"""
import csv
import hashlib
import itertools
import json
import os
import pickle
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lab6
from lab6 import (EPS, e_step, m_step, log_likelihood, run_em, mdl,
                  merge_closest, estimate_order, pair_distances, closest_pair,
                  merge_pair, mdl_penalty, num_parameters)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DATA_DIR = os.path.join(RES, "data")
RUN_DIR = os.path.join(RES, "runs")
for d in (RES, DATA_DIR, RUN_DIR):
    os.makedirs(d, exist_ok=True)

# ------------------------------------------------------------- Step 4 constants
N, P_DIM, M_TRUE = 500, 2, 3
TRUE_W = np.array([0.4, 0.4, 0.2])
TRUE_MU = np.array([[2.0, 2.0], [-2.0, -2.0], [5.5, 2.0]])
TRUE_R = np.array([[[1.0, 0.1], [0.1, 1.0]],
                   [[1.0, -0.1], [-0.1, 1.0]],
                   [[1.0, 0.2], [0.2, 0.5]]])
DATA_SEED = 0
NUM_ITERS = 20
RANDOM_START_SEEDS = [0, 1, 2, 3, 4]
MAX_ORDER = 9

CLASS_COLORS = ["#1f77b4", "#d62728", "#2ca02c"]   # true class 0, 1, 2
CODE_HASH = hashlib.sha256(open(lab6.__file__, "rb").read()).hexdigest()[:16]

# ------------------------------------------------------------- logging
_log = open(os.path.join(RES, "output_log.txt"), "w")


def log(*args):
    s = " ".join(str(a) for a in args)
    print(s, flush=True)
    _log.write(s + "\n")
    _log.flush()


def section(title):
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)


def fmt_mat(R):
    return "[[%.4f, %.4f], [%.4f, %.4f]]" % (R[0, 0], R[0, 1], R[1, 0], R[1, 1])


def fmt_vec(v):
    return "[" + ", ".join("%.4f" % x for x in v) + "]"


def cached(name, compute):
    """Load results/runs/<name>.pkl if it was made by the current lab6.py."""
    path = os.path.join(RUN_DIR, name + ".pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if obj.get("code_hash") == CODE_HASH:
            log("  [cache] reusing %s (computed %s)" % (os.path.relpath(path, HERE), obj["when"]))
            return obj["value"]
        log("  [cache] %s is stale (lab6.py changed); recomputing" % os.path.relpath(path, HERE))
    t0 = time.time()
    value = compute()
    with open(path, "wb") as f:
        pickle.dump({"code_hash": CODE_HASH, "when": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "value": value}, f)
    log("  [run] computed %s in %.2f s" % (name, time.time() - t0))
    return value


def best_permutation(est_means, true_means):
    """perm[k] = estimated component matched to true component k, choosing the
    one-to-one pairing with the smallest total Euclidean mean distance."""
    K = len(true_means)
    best, best_cost = None, np.inf
    for perm in itertools.permutations(range(len(est_means)), K):
        c = sum(np.linalg.norm(est_means[perm[k]] - true_means[k]) for k in range(K))
        if c < best_cost:
            best, best_cost = perm, c
    return list(best), best_cost


# ============================================================= Step 4: data, D1
def step4_data():
    section("Step 4: data (D1)")
    path = os.path.join(DATA_DIR, "step4_data.npz")
    if os.path.exists(path):
        d = np.load(path)
        log("  [cache] loading %s (generated once, reused)" % os.path.relpath(path, HERE))
        return d["y"], d["x"]
    # Sampling order: for n = 0..N-1, draw the label x_n from pi, then draw
    # y_n ~ N(mu_{x_n}, R_{x_n}), all from one generator default_rng(0).
    rng = np.random.default_rng(DATA_SEED)
    x = np.empty(N, dtype=np.int64)
    y = np.empty((N, P_DIM))
    for n in range(N):
        x[n] = rng.choice(M_TRUE, p=TRUE_W)
        y[n] = rng.multivariate_normal(TRUE_MU[x[n]], TRUE_R[x[n]])
    np.savez(path, y=y, x=x, true_weights=TRUE_W, true_means=TRUE_MU, true_covariances=TRUE_R,
             note="rng=np.random.default_rng(0); per sample: x_n=rng.choice(3,p=pi) then "
                  "y_n=rng.multivariate_normal(mu[x_n],R[x_n])")
    log("  [run] generated and saved %s" % os.path.relpath(path, HERE))
    return y, x


def plot_d1(y, x):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for k in range(M_TRUE):
        s = x == k
        ax.scatter(y[s, 0], y[s, 1], s=12, color=CLASS_COLORS[k], alpha=0.75,
                   label="class %d (n=%d)" % (k, s.sum()))
    ax.set_aspect("equal")
    ax.set_xlabel("$y_1$"); ax.set_ylabel("$y_2$")
    ax.set_title("D1: 500 samples, true classes")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "D1_data_scatter.png"), dpi=150); plt.close(fig)


# ============================================================= Step 7: checks, D4 (+ D10 function checks)
def run_checks(y, x):
    section("Step 7: checks (D4) and checks of the D10 functions")
    checks = {}

    def record(name, passed, **numbers):
        checks[name] = {"passed": bool(passed), **numbers}
        log("  %-46s %s  %s" % (name, "PASS" if passed else "FAIL",
                                ", ".join("%s=%s" % (k, v) for k, v in numbers.items())))

    init_w = np.full(3, 1 / 3); init_mu = y[:3].copy(); init_R = np.tile(np.eye(2), (3, 1, 1))

    # ---- e_step
    far = np.array([[1000.0, 1000.0]])
    Yf = np.vstack([y, far])
    worst = 0.0; any_bad = False
    for (w, mu, R) in [(TRUE_W, TRUE_MU, TRUE_R), (init_w, init_mu, init_R)]:
        Pm = e_step(Yf, w, mu, R)
        worst = max(worst, float(np.max(np.abs(Pm.sum(axis=1) - 1))))
        any_bad |= (not np.all(np.isfinite(Pm))) or Pm.min() < 0 or Pm.max() > 1
    P_far = e_step(far, TRUE_W, TRUE_MU, TRUE_R)[0]
    # what a direct (non-log-domain) evaluation of (6) gives at the far point
    with np.errstate(all="ignore"):
        dens = np.array([np.exp(-0.5 * (far[0] - TRUE_MU[m]) @ np.linalg.inv(TRUE_R[m]) @ (far[0] - TRUE_MU[m]))
                         / (2 * np.pi * np.sqrt(np.linalg.det(TRUE_R[m]))) for m in range(3)])
        naive = TRUE_W * dens / np.sum(TRUE_W * dens)
    P1 = e_step(y, np.array([1.0]), TRUE_MU[:1], TRUE_R[:1])
    record("e_step: rows sum to 1 (incl. far point)",
           worst <= 1e-12 and not any_bad and np.allclose(P1, 1.0),
           max_abs_rowsum_error="%.3e" % worst, far_point="(1000,1000)",
           P_far=fmt_vec(P_far), direct_eval_at_far_point=str(naive.tolist()),
           M1_all_ones=bool(np.allclose(P1, 1.0)))

    # ---- m_step: hard assignments from the true labels
    Ph = np.eye(3)[x]
    w_h, mu_h, R_h = m_step(y, Ph)
    w_d = np.array([np.mean(x == k) for k in range(3)])
    mu_d = np.array([y[x == k].mean(axis=0) for k in range(3)])
    R_d = np.array([np.cov(y[x == k].T, bias=True) for k in range(3)]) + EPS * np.eye(2)
    ew, em, eR = (float(np.max(np.abs(a - b))) for a, b in [(w_h, w_d), (mu_h, mu_d), (R_h, R_d)])
    pd = all(np.linalg.eigvalsh(Rm).min() > 0 for Rm in R_h)
    record("m_step: hard labels reproduce labeled ML (5)",
           max(ew, em, eR) < 1e-12 and abs(w_h.sum() - 1) < 1e-12 and pd,
           max_abs_err_weights="%.3e" % ew, max_abs_err_means="%.3e" % em,
           max_abs_err_covariances="%.3e" % eR, weights_sum_minus_1="%.1e" % (w_h.sum() - 1))

    # ---- log_likelihood: M = 1 against a direct Gaussian log density
    worst_rel = 0.0
    for mu0, R0 in [(TRUE_MU[0], TRUE_R[0]), (np.array([1.0, -1.0]), np.array([[2.0, 0.3], [0.3, 1.0]])),
                    (y.mean(axis=0), np.cov(y.T, bias=True))]:
        Ri = np.linalg.inv(R0); dt = np.linalg.det(R0); dlt = y - mu0
        direct = float(np.sum(-np.log(2 * np.pi) - 0.5 * np.log(dt) - 0.5 * np.einsum("ni,ij,nj->n", dlt, Ri, dlt)))
        ours = log_likelihood(y, np.array([1.0]), mu0[None], R0[None])
        worst_rel = max(worst_rel, abs(ours - direct) / abs(direct))
    perm = [2, 0, 1]
    ll_a = log_likelihood(y, TRUE_W, TRUE_MU, TRUE_R)
    ll_b = log_likelihood(y, TRUE_W[perm], TRUE_MU[perm], TRUE_R[perm])
    record("log_likelihood: M=1 equals direct Gaussian sum",
           worst_rel < 1e-9 and abs(ll_a - ll_b) < 1e-9 * abs(ll_a),
           max_rel_err_over_3_cases="%.3e" % worst_rel, example_direct="%.6f" % direct,
           example_ours="%.6f" % ours, perm_invariance_diff="%.1e" % (ll_a - ll_b))

    # ---- run_em: monotonicity (Step 8 initialization) and stability at the truth
    _, _, _, lls = run_em(y, init_w, init_mu, init_R, NUM_ITERS)
    incs = np.diff(lls)
    largest_decrease = float(max(0.0, -incs.min()))
    record("run_em: log likelihood nondecreasing (Step 8)",
           incs.min() >= -1e-9 * abs(lls[-1]) and len(lls) == NUM_ITERS + 1,
           largest_decrease="%.3e" % largest_decrease, smallest_increment="%.3e" % incs.min(),
           num_values=len(lls))
    wt, mt, Rt, llt = run_em(y, TRUE_W, TRUE_MU, TRUE_R, NUM_ITERS)
    dw, dm, dR = (float(np.max(np.abs(a - b))) for a, b in [(wt, TRUE_W), (mt, TRUE_MU), (Rt, TRUE_R)])
    dec_t = float(max(0.0, -np.diff(llt).min()))
    record("run_em: started at truth, stays near truth",
           dw < 0.05 and dm < 0.25 and dR < 0.25 and dec_t <= 1e-9 * abs(llt[-1]),
           max_abs_dev_weights="%.4f" % dw, max_abs_dev_means="%.4f" % dm,
           max_abs_dev_covariances="%.4f" % dR, ll_at_truth="%.4f" % llt[0],
           ll_after_20="%.4f" % llt[-1], largest_decrease="%.3e" % dec_t,
           tolerance="weights<0.05, means<0.25, cov<0.25")
    checks["_run_em_at_truth_params"] = {"weights": wt.tolist(), "means": mt.tolist(), "covariances": Rt.tolist()}

    # ---- D10 functions (spec invariants)
    ll3 = log_likelihood(y, TRUE_W, TRUE_MU, TRUE_R)
    pen_true = 0.5 * (6 * 3 - 1) * np.log(1000)
    d_pen = mdl(y, TRUE_W, TRUE_MU, TRUE_R) + ll3 - pen_true
    d_pen2 = mdl(y, init_w, init_mu, init_R) + log_likelihood(y, init_w, init_mu, init_R) - pen_true
    record("mdl: penalty = 0.5*(6M-1)*log(1000), param-free",
           abs(d_pen) < 1e-9 and abs(d_pen2) < 1e-9 and num_parameters(3, 2) == 17,
           L3=num_parameters(3, 2), penalty_M3="%.6f" % pen_true,
           err_true_params="%.1e" % d_pen, err_init_params="%.1e" % d_pen2)

    rng = np.random.default_rng(123)   # synthetic parameters for the merge test only
    M5 = 5
    w5 = rng.dirichlet(np.ones(M5)); mu5 = rng.normal(size=(M5, 2)) * 3
    A = rng.normal(size=(M5, 2, 2)); R5 = A @ np.transpose(A, (0, 2, 1)) + 0.3 * np.eye(2)
    mu5[3] = mu5[1]; R5[3] = R5[1]; w5[3] = w5[1]          # components 1 and 3 identical
    w5 = w5 / w5.sum()
    D = pair_distances(y, w5, mu5, R5)
    l, m = closest_pair(y, w5, mu5, R5)
    w4, mu4, R4 = merge_closest(y, w5, mu5, R5)
    pi_, mu_, Rm_ = merge_pair(w5, mu5, R5, l, m)
    mom1 = float(np.max(np.abs(pi_ * mu_ - (w5[l] * mu5[l] + w5[m] * mu5[m]))))
    mom2 = float(np.max(np.abs(pi_ * (Rm_ + np.outer(mu_, mu_))
                               - sum(w5[j] * (R5[j] + np.outer(mu5[j], mu5[j])) for j in (l, m)))))
    others = [j for j in range(M5) if j not in (l, m)]
    others_new = [j if j < m else j - 1 for j in others]
    unchanged = all(np.array_equal(R4[jn], R5[j]) and np.array_equal(mu4[jn], mu5[j]) and w4[jn] == w5[j]
                    for j, jn in zip(others, others_new))
    finite_D = D[np.isfinite(D)]
    record("merge_closest: invariants (synthetic M=5)",
           (l, m) == (1, 3) and w4.shape == (4,) and mu4.shape == (4, 2) and R4.shape == (4, 2, 2)
           and abs(w4.sum() - 1) < 1e-12 and mom1 < 1e-12 and mom2 < 1e-12 and unchanged
           and finite_D.min() >= -1e-9,
           merged_pair=(l, m), d_identical="%.1e" % D[1, 3], min_d="%.3e" % finite_D.min(),
           moment1_err="%.1e" % mom1, moment2_err="%.1e" % mom2, others_unchanged=unchanged)

    small = estimate_order(y, 4, y[:4], 3)
    h = small["history"]
    mono = all(h[i + 1]["mdl"] <= h[i]["mdl"] + 1e-9 * abs(h[i]["mdl"])
               for i in range(len(h) - 1) if h[i]["kind"] == "em" and h[i + 1]["kind"] == "em"
               and h[i]["M"] == h[i + 1]["M"])
    last_ok = all(abs(small["mdl"][M] - [e for e in h if e["kind"] == "em" and e["M"] == M][-1]["mdl"]) < 1e-9
                  for M in small["orders"])
    record("estimate_order: invariants (small run M_o=4, 3 its)",
           len(h) == 4 * 3 + 3 and h[-1]["cum_iter"] == 12 and mono and last_ok
           and all(len(small["params"][M][0]) == M for M in small["orders"]),
           history_len=len(h), expected=4 * 3 + 3, within_order_nonincreasing=mono)

    all_pass = all(v["passed"] for k, v in checks.items() if not k.startswith("_"))
    with open(os.path.join(RES, "D4_checks.json"), "w") as f:
        json.dump(checks, f, indent=2, default=str)
    with open(os.path.join(RES, "D4_checks.md"), "w") as f:
        f.write("# D4 — check results (generated by run_lab6.py)\n\n")
        f.write("Checks 1-5 are the four required Step 7 checks (run_em has two parts). "
                "The last three test the D10 functions against their spec invariants.\n\n")
        for k, v in checks.items():
            if k.startswith("_"):
                continue
            f.write("## %s — %s\n\n" % (k, "PASS" if v["passed"] else "FAIL"))
            for kk, vv in v.items():
                if kk != "passed":
                    f.write("* %s: `%s`\n" % (kk, vv))
            f.write("\n")
    if not all_pass:
        log("\n  SOME CHECKS FAILED. Stopping before the experiments.")
        sys.exit(1)
    log("  all checks passed")
    return checks


# ============================================================= Step 8: D5-D7
def step8(y, x):
    section("Step 8: M = 3, initial means = first three samples (D5, D6, D7)")
    w0 = np.full(3, 1 / 3); mu0 = y[:3].copy(); R0 = np.tile(np.eye(2), (3, 1, 1))
    log("  initial means:", fmt_vec(mu0[0]), fmt_vec(mu0[1]), fmt_vec(mu0[2]))
    w, mu, R, lls = cached("step8", lambda: run_em(y, w0, mu0, R0, NUM_ITERS))
    cost = -np.array(lls)
    for k in range(1, NUM_ITERS + 1):
        log("  iter %2d  cost %.6f  decrease %.6f" % (k, cost[k], cost[k - 1] - cost[k]))
    still = cost[NUM_ITERS - 1] - cost[NUM_ITERS] > 1e-6
    log("  cost decrease at iteration 20: %.6g -> still decreasing: %s" % (cost[19] - cost[20], still))

    with open(os.path.join(RES, "D5_step8_history.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["iteration", "log_likelihood", "cost", "decrease_from_previous"])
        for k in range(NUM_ITERS + 1):
            wr.writerow([k, "%.10f" % lls[k], "%.10f" % cost[k], "" if k == 0 else "%.10f" % (cost[k - 1] - cost[k])])

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    its = np.arange(1, NUM_ITERS + 1)
    axs[0].plot(its, cost[1:], "o-")
    axs[0].set_xlabel("iteration"); axs[0].set_ylabel(r"cost $-\log p(y|M,\theta)$")
    axs[0].set_title("D5: cost vs iteration (M=3, Step 8)"); axs[0].set_xticks(its[::1]); axs[0].grid(alpha=0.3)
    axs[1].semilogy(its, np.maximum(cost[:-1] - cost[1:], 1e-16), "o-", color="C1")
    axs[1].set_xlabel("iteration k"); axs[1].set_ylabel("cost decrease, iter k-1 to k (log scale)")
    axs[1].set_title("D5 (detail): per-iteration decrease"); axs[1].set_xticks(its); axs[1].grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "D5_cost_vs_iteration.png"), dpi=150); plt.close(fig)

    # D6: matching and table
    perm, dist = best_permutation(mu, TRUE_MU)
    log("  matching (true k -> estimated j):", {k: perm[k] for k in range(3)}, " total mean distance %.4f" % dist)
    rows = []
    for k in range(3):
        j = perm[k]
        rows.append({"true_k": k, "est_j": j, "pi_true": TRUE_W[k], "pi_est": w[j],
                     "mu_true": TRUE_MU[k].tolist(), "mu_est": mu[j].tolist(),
                     "R_true": TRUE_R[k].tolist(), "R_est": R[j].tolist()})
    with open(os.path.join(RES, "D6_parameter_table.md"), "w") as f:
        f.write("# D6 — estimated vs true parameters, Step 8 (M = 3, 20 iterations)\n\n")
        f.write("Estimated components matched to true ones by the permutation with the smallest "
                "total Euclidean mean distance (%.4f).\n\n" % dist)
        f.write("| true k | est. j | pi true | pi est. | mu true | mu est. | R true | R est. |\n|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write("| %d | %d | %.3f | %.4f | %s | %s | %s | %s |\n" % (
                r["true_k"], r["est_j"], r["pi_true"], r["pi_est"], fmt_vec(r["mu_true"]), fmt_vec(r["mu_est"]),
                fmt_mat(np.array(r["R_true"])), fmt_mat(np.array(r["R_est"]))))
    with open(os.path.join(RES, "D6_parameter_table.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["true_k", "est_j", "pi_true", "pi_est", "mu1_true", "mu1_est", "mu2_true", "mu2_est",
                     "R11_true", "R11_est", "R12_true", "R12_est", "R22_true", "R22_est"])
        for r in rows:
            Rt, Re = np.array(r["R_true"]), np.array(r["R_est"])
            wr.writerow([r["true_k"], r["est_j"], r["pi_true"], "%.6f" % r["pi_est"],
                         r["mu_true"][0], "%.6f" % r["mu_est"][0], r["mu_true"][1], "%.6f" % r["mu_est"][1],
                         Rt[0, 0], "%.6f" % Re[0, 0], Rt[0, 1], "%.6f" % Re[0, 1], Rt[1, 1], "%.6f" % Re[1, 1]])
    for r in rows:
        log("  true %d <-> est %d: pi %.3f vs %.4f | mu %s vs %s | R %s vs %s" % (
            r["true_k"], r["est_j"], r["pi_true"], r["pi_est"], fmt_vec(r["mu_true"]), fmt_vec(r["mu_est"]),
            fmt_mat(np.array(r["R_true"])), fmt_mat(np.array(r["R_est"]))))

    # D7: hard labels
    Pn = e_step(y, w, mu, R)
    xhat = Pn.argmax(axis=1)
    est_to_true = {perm[k]: k for k in range(3)}
    xhat_true = np.array([est_to_true[j] for j in xhat])
    disagree = float(np.mean(xhat_true != x))
    log("  D7: hard-label disagreement with true labels (nearest-mean matching, as required): %d / %d = %.4f"
        % (np.sum(xhat_true != x), N, disagree))
    # context only: the smallest disagreement over all 3! label maps
    min_dis = min(float(np.mean(np.array(pm)[xhat] != x)) for pm in itertools.permutations(range(3)))
    log("  D7 (context): smallest disagreement over all 6 label permutations: %.4f" % min_dis)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for j in range(3):
        s = xhat == j
        ax.scatter(y[s, 0], y[s, 1], s=12, color=CLASS_COLORS[est_to_true[j]], alpha=0.75,
                   label="est. comp. %d (n=%d)" % (j, s.sum()))
    wrong = xhat_true != x
    ax.scatter(y[wrong, 0], y[wrong, 1], s=50, facecolors="none", edgecolors="k", lw=0.8,
               label="disagrees with true (%d)" % wrong.sum())
    ax.scatter(mu[:, 0], mu[:, 1], marker="X", s=200, c="k", edgecolors="w", label="estimated means")
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("D7: hard labels, Step 8 (disagreement %.1f%%)" % (100 * disagree))
    ax.set_xlabel("$y_1$"); ax.set_ylabel("$y_2$")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "D7_hard_labels.png"), dpi=150); plt.close(fig)
    return {"weights": w, "means": mu, "covariances": R, "lls": lls, "final_cost": float(cost[-1]),
            "still_decreasing": bool(still), "decrease_at_20": float(cost[19] - cost[20]),
            "perm": perm, "disagreement": disagree, "n_disagree": int(wrong.sum()),
            "min_disagreement_any_perm": min_dis}


# ============================================================= Step 9: D8-D9
def step9(y, s8):
    section("Step 9: five random starts, M = 3 (D8, D9)")
    pred = os.path.join(RES, "D8_prediction_AI.md")
    if not os.path.exists(pred):
        log("  The prediction file results/D8_prediction_AI.md must exist before Step 9 runs.")
        sys.exit(1)
    log("  prediction on file:", os.path.relpath(pred, HERE))
    runs = {}
    for s in RANDOM_START_SEEDS:
        idx = np.random.default_rng(s).choice(500, size=3, replace=False)
        mu0 = y[idx]
        w0 = np.full(3, 1 / 3); R0 = np.tile(np.eye(2), (3, 1, 1))
        log("  seed %d: idx=%s" % (s, idx.tolist()))
        w, mu, R, lls = cached("step9_seed%d" % s, lambda: run_em(y, w0, mu0, R0, NUM_ITERS))
        perm, dist = best_permutation(mu, TRUE_MU)
        runs[s] = {"idx": idx.tolist(), "init_means": mu0, "weights": w, "means": mu, "covariances": R,
                   "lls": lls, "final_cost": -lls[-1], "perm": perm, "mean_match_dist": dist,
                   "max_decrease": float(max(0.0, -np.diff(lls).min()))}
        log("    final cost %.6f   matched mean distance %.4f   weights %s" % (-lls[-1], dist, fmt_vec(w)))

    # D8 plot and table
    fig, ax = plt.subplots(figsize=(8, 5))
    its = np.arange(1, NUM_ITERS + 1)
    ax.plot(its, -np.array(s8["lls"][1:]), "k-", lw=2.5, label="Step 8 (first 3 samples)")
    for s in RANDOM_START_SEEDS:
        ax.plot(its, -np.array(runs[s]["lls"][1:]), "o-", ms=3, label="Step 9 seed %d" % s)
    ax.set_xlabel("iteration"); ax.set_ylabel(r"cost $-\log p(y|M,\theta)$"); ax.set_xticks(its)
    ax.set_title("D8: cost vs iteration, six M = 3 runs"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(RES, "D8_cost_curves.png"), dpi=150); plt.close(fig)

    best = min([s8["final_cost"]] + [r["final_cost"] for r in runs.values()])
    with open(os.path.join(RES, "D8_final_costs.md"), "w") as f:
        f.write("# D8 — final cost after 20 iterations, six M = 3 runs\n\n")
        f.write("| run | initial mean indices | final cost | minus best | still decreasing at 20? (drop) |\n|---|---|---|---|---|\n")
        f.write("| Step 8 | [0, 1, 2] | %.4f | %.4f | %.3g |\n" % (s8["final_cost"], s8["final_cost"] - best, s8["decrease_at_20"]))
        for s in RANDOM_START_SEEDS:
            r = runs[s]; c = -np.array(r["lls"])
            f.write("| seed %d | %s | %.4f | %.4f | %.3g |\n" % (s, r["idx"], r["final_cost"], r["final_cost"] - best, c[19] - c[20]))
    with open(os.path.join(RES, "D8_histories.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["iteration", "step8"] + ["seed%d" % s for s in RANDOM_START_SEEDS])
        for k in range(NUM_ITERS + 1):
            wr.writerow([k, "%.10f" % -s8["lls"][k]] + ["%.10f" % -runs[s]["lls"][k] for s in RANDOM_START_SEEDS])

    # prediction vs result (facts only; the narrative is in the report draft)
    diffs = {s: runs[s]["final_cost"] - s8["final_cost"] for s in RANDOM_START_SEEDS}
    same = {s: abs(d) < 0.5 for s, d in diffs.items()}
    all_same = all(same.values())
    with open(os.path.join(RES, "D8_prediction_vs_result.md"), "w") as f:
        f.write("# D8 — AI prediction vs. actual result (generated after running Step 9)\n\n")
        f.write("AI prediction (see `D8_prediction_AI.md`, recorded before running): **not all five random "
                "starts reach the Step 8 cost; at least one gets stuck at a clearly higher cost.**\n\n")
        f.write("Step 8 final cost: %.4f\n\n" % s8["final_cost"])
        f.write("| seed | final cost | cost - Step 8 | same as Step 8? (|diff| < 0.5) |\n|---|---|---|---|\n")
        for s in RANDOM_START_SEEDS:
            f.write("| %d | %.4f | %+.4f | %s |\n" % (s, runs[s]["final_cost"], diffs[s], "yes" if same[s] else "no"))
        f.write("\nAll five reached the Step 8 cost: **%s**. The literal one-line prediction was **%s**.\n"
                % ("yes" if all_same else "no", "wrong" if all_same else "right"))
        lower = [s for s in RANDOM_START_SEEDS if diffs[s] < -0.5]
        higher = [s for s in RANDOM_START_SEEDS if diffs[s] > 0.5]
        f.write("\nSeeds with a clearly lower cost than Step 8: %s. Seeds with a clearly higher cost: %s.\n"
                % (lower or "none", higher or "none"))
        if lower:
            f.write("\n**Where the reasoning behind the prediction was wrong:** the prediction assumed that Step 8 "
                    "had found the good optimum and that the random starts might fall short of it. In fact "
                    "Step 8 is itself stuck in a poor local maximum (its cost is %.2f above the best run), "
                    "so %d of the five random starts did *better* than Step 8.\n"
                    % (s8["final_cost"] - best, len(lower)))
    log("  prediction (not all reach Step 8 cost) was %s; differences vs Step 8: %s" % (
        "WRONG" if all_same else "RIGHT", {s: round(d, 4) for s, d in diffs.items()}))

    # D9 scatter plots
    fig, axs = plt.subplots(2, 3, figsize=(15, 9.5))
    for ax, s in zip(axs.flat, RANDOM_START_SEEDS):
        r = runs[s]
        Pn = e_step(y, r["weights"], r["means"], r["covariances"])
        xhat = Pn.argmax(axis=1)
        est_to_true = {r["perm"][k]: k for k in range(3)}
        for j in range(3):
            sel = xhat == j
            ax.scatter(y[sel, 0], y[sel, 1], s=10, color=CLASS_COLORS[est_to_true[j]], alpha=0.7,
                       label="comp %d: n=%d, $\\pi$=%.2f" % (j, sel.sum(), r["weights"][j]))
        ax.scatter(r["means"][:, 0], r["means"][:, 1], marker="X", s=180, c="k", edgecolors="w", label="est. means")
        ax.scatter(r["init_means"][:, 0], r["init_means"][:, 1], marker="^", s=90, facecolors="none",
                   edgecolors="m", lw=1.5, label="initial means")
        ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="lower right")
        ax.set_title("D9: seed %d, final cost %.2f" % (s, r["final_cost"]))
        r["cluster_sizes"] = [int((xhat == j).sum()) for j in range(3)]
    axs.flat[-1].axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "D9_random_start_scatter.png"), dpi=150); plt.close(fig)
    with open(os.path.join(RES, "D9_random_start_params.md"), "w") as f:
        f.write("# D9 — fitted parameters of the five random starts\n\n")
        for s in RANDOM_START_SEEDS:
            r = runs[s]
            f.write("## seed %d (idx %s), final cost %.4f\n\n| comp | pi | mu | R | hard-label count |\n|---|---|---|---|---|\n"
                    % (s, r["idx"], r["final_cost"]))
            for j in range(3):
                f.write("| %d | %.4f | %s | %s | %d |\n" % (j, r["weights"][j], fmt_vec(r["means"][j]),
                                                         fmt_mat(r["covariances"][j]), r["cluster_sizes"][j]))
            f.write("\n")
    return runs


# ============================================================= Step 10: D11-D12
def step10(y):
    section("Step 10: order estimation by merging, M_o = 9 (D11, D12)")
    res = cached("step10_estimate_order", lambda: estimate_order(y, MAX_ORDER, y[:MAX_ORDER], NUM_ITERS))
    for M in res["orders"]:
        lls = res["log_likelihoods"][M]
        w = res["params"][M][0]
        log("  M=%d  MDL %.4f  cost %.4f  penalty %.4f  min weight %.4f  largest decrease %.2e%s" % (
            M, res["mdl"][M], -lls[-1], mdl_penalty(M, N, P_DIM), w.min(), max(0.0, -np.diff(lls).min()),
            ("   merge pair %s" % (res["merged_pair"][M],)) if M > 1 else ""))
    log("  M_hat = %d (true M = 3)" % res["M_hat"])

    with open(os.path.join(RES, "D11_mdl_history.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["cum_iter", "order_M", "kind", "mdl"])
        for e in res["history"]:
            wr.writerow([e["cum_iter"], e["M"], e["kind"], "%.10f" % e["mdl"]])

    # D11
    h = res["history"]
    em = [e for e in h if e["kind"] == "em"]
    mg = [e for e in h if e["kind"] == "merge"]
    fig, axs = plt.subplots(2, 1, figsize=(12, 9))
    for ax, zoom in zip(axs, (False, True)):
        hh = [e for e in h if not (zoom and e["M"] == 1)]
        ys = [e["mdl"] for e in hh]
        ax.plot([e["cum_iter"] for e in hh], ys, "-", color="0.6", lw=1, zorder=1)
        ee = [e for e in em if not (zoom and e["M"] == 1)]
        ax.scatter([e["cum_iter"] for e in ee], [e["mdl"] for e in ee], s=10, c=[e["M"] for e in ee],
                   cmap="viridis", vmin=1, vmax=MAX_ORDER, zorder=2, label="after an EM iteration")
        mm = [e for e in mg if not (zoom and e["M"] == 1)]
        ax.scatter([e["cum_iter"] for e in mm], [e["mdl"] for e in mm], s=60, marker="D", facecolors="none",
                   edgecolors="r", lw=1.5, zorder=3, label="right after a merge")
        for e in mg:
            ax.axvline(e["cum_iter"], color="r", ls=":", lw=0.8, zorder=0)
        top = max(ys) + 0.04 * (max(ys) - min(ys))
        for M in res["orders"]:
            if zoom and M == 1:
                continue
            mid = np.mean([e["cum_iter"] for e in em if e["M"] == M])
            ax.text(mid, top, "M=%d" % M, ha="center", va="bottom", fontsize=9)
        ax.set_ylim(min(ys) - 0.05 * (max(ys) - min(ys)), top + 0.1 * (max(ys) - min(ys)))
        ax.set_xlim(0, MAX_ORDER * NUM_ITERS + 2)
        ax.set_xlabel("cumulative EM iterations"); ax.set_ylabel("MDL")
        ax.grid(alpha=0.3); ax.legend(loc="lower left")
    axs[0].set_title("D11: MDL after each EM iteration; red dotted lines and diamonds mark merges (full run)")
    axs[1].set_title("D11 (zoom): same data, M = 9 down to 2 (the merge 2 -> 1 point is in the top panel)")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "D11_mdl_vs_iterations.png"), dpi=150); plt.close(fig)

    # D12
    Ms = sorted(res["mdl"]); vals = [res["mdl"][M] for M in Ms]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(Ms, vals, "o-")
    Mh = res["M_hat"]
    ax.plot([Mh], [res["mdl"][Mh]], "r*", ms=18, label=r"$\hat M$ = %d (minimum MDL %.2f)" % (Mh, res["mdl"][Mh]))
    ax.set_xlabel("M"); ax.set_ylabel("MDL(M)"); ax.set_xticks(Ms)
    ax.set_title("D12: MDL(M); true M = 3"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(RES, "D12_mdl_vs_M.png"), dpi=150); plt.close(fig)

    with open(os.path.join(RES, "D12_mdl_table.md"), "w") as f:
        f.write("# D12 — MDL(M) after 20 EM iterations at each order\n\n")
        f.write("| M | L(M) | cost -log p | penalty | MDL(M) | merged pair (M -> M-1) |\n|---|---|---|---|---|---|\n")
        for M in Ms:
            f.write("| %d | %d | %.4f | %.4f | %.4f%s | %s |\n" % (
                M, num_parameters(M, P_DIM), -res["log_likelihoods"][M][-1], mdl_penalty(M, N, P_DIM),
                res["mdl"][M], " **(min)**" if M == Mh else "", res["merged_pair"].get(M, "-")))
        f.write("\nM_hat = %d; true M = 3; equal: %s\n" % (Mh, Mh == 3))
    with open(os.path.join(RES, "D12_params_by_order.md"), "w") as f:
        f.write("# Parameters theta*(M) at each order (Step 10)\n\n")
        for M in res["orders"]:
            w, mu, R = res["params"][M]
            f.write("## M = %d\n\n| comp | pi | mu | R |\n|---|---|---|---|\n" % M)
            for j in range(M):
                f.write("| %d | %.4f | %s | %s |\n" % (j, w[j], fmt_vec(mu[j]), fmt_mat(R[j])))
            f.write("\n")
    return res


# ============================================================= Step 11
def step11(y, x, s8, runs, res):
    section("Step 11: merge-search M = 3 model vs Step 8/9 M = 3 fits")
    w, mu, R = res["params"][3]
    c_merge = -res["log_likelihoods"][3][-1]
    perm, dist = best_permutation(mu, TRUE_MU)
    xhat = e_step(y, w, mu, R).argmax(axis=1)
    est_to_true = {perm[k]: k for k in range(3)}
    dis = float(np.mean(np.array([est_to_true[j] for j in xhat]) != x))
    rows = [("merge search (M=3)", c_merge)] + [("Step 8", s8["final_cost"])] + \
           [("Step 9 seed %d" % s, runs[s]["final_cost"]) for s in RANDOM_START_SEEDS]
    best9 = min(runs[s]["final_cost"] for s in RANDOM_START_SEEDS)
    with open(os.path.join(RES, "D13_step11_comparison.md"), "w") as f:
        f.write("# Step 11 — M = 3 costs (for D13)\n\n| model | final cost | minus merge-search cost |\n|---|---|---|\n")
        for name, c in rows:
            f.write("| %s | %.4f | %+.4f |\n" % (name, c, c - c_merge))
        f.write("\nMerge-search M = 3 model: weights %s; matched mean distance to truth %.4f; "
                "hard-label disagreement %.4f (true labels used only for this comparison).\n"
                % (fmt_vec(w), dist, dis))
        f.write("Initial means at M = 3 (after merging the M = 4 solution) are the M = 4 means with one pair "
                "merged; see D12_params_by_order.md.\n")
    for name, c in rows:
        log("  %-22s cost %.4f  (%+.4f vs merge)" % (name, c, c - c_merge))
    log("  merge-search M=3: matched mean distance %.4f, disagreement %.4f" % (dist, dis))
    return {"cost_merge_M3": c_merge, "best_step9": best9, "disagreement_merge_M3": dis,
            "mean_dist_merge_M3": dist}


# ============================================================= main
def main():
    t0 = time.time()
    log("Lab 6 run started %s   numpy %s   lab6.py hash %s" % (time.strftime("%Y-%m-%d %H:%M:%S"),
                                                             np.__version__, CODE_HASH))
    log("RNG: numpy.random.default_rng (PCG64); data seed 0; random starts use default_rng(s), s=0..4")
    y, x = step4_data()
    log("  y shape %s, label counts %s, first three samples %s" % (
        y.shape, np.bincount(x, minlength=3).tolist(), [fmt_vec(v) for v in y[:3]]))
    plot_d1(y, x)
    checks = run_checks(y, x)
    s8 = step8(y, x)
    runs = step9(y, s8)
    res = step10(y)
    s11 = step11(y, x, s8, runs, res)

    # monotonicity across every EM run in the lab
    all_runs = {"step8": s8["lls"], **{"step9_seed%d" % s: runs[s]["lls"] for s in RANDOM_START_SEEDS},
                **{"step10_M%d" % M: res["log_likelihoods"][M] for M in res["orders"]}}
    worst = {k: float(max(0.0, -np.diff(v).min())) for k, v in all_runs.items()}
    log("\n  largest log-likelihood decrease over all %d EM runs: %.3e (%s)" % (
        len(worst), max(worst.values()), max(worst, key=worst.get)))

    summary = {
        "rng": "numpy.random.default_rng (PCG64)",
        "label_counts": np.bincount(x, minlength=3).tolist(),
        "first_three_samples": y[:3].tolist(),
        "checks_all_pass": all(v["passed"] for k, v in checks.items() if not k.startswith("_")),
        "step8": {"final_cost": s8["final_cost"], "still_decreasing": s8["still_decreasing"],
                  "decrease_at_20": s8["decrease_at_20"], "disagreement": s8["disagreement"],
                  "n_disagree": s8["n_disagree"]},
        "step9": {s: {"final_cost": runs[s]["final_cost"], "idx": runs[s]["idx"],
                      "weights": runs[s]["weights"].tolist(), "means": runs[s]["means"].tolist(),
                      "mean_match_dist": runs[s]["mean_match_dist"], "cluster_sizes": runs[s]["cluster_sizes"]}
                  for s in RANDOM_START_SEEDS},
        "step10": {"mdl": res["mdl"], "M_hat": res["M_hat"], "merged_pair": res["merged_pair"],
                   "cost": {M: -res["log_likelihoods"][M][-1] for M in res["orders"]}},
        "step11": s11,
        "largest_decrease_per_run": worst,
    }
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    log("\nDone in %.1f s. Outputs in %s" % (time.time() - t0, os.path.relpath(RES, HERE)))


if __name__ == "__main__":
    main()
