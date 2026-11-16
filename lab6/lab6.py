"""Lab 6: The EM algorithm for Gaussian mixtures, and order estimation by merging.

The seven functions follow the specifications in results/D3_specifications.md
and results/D10_specifications.md. Parameters are kept as three arrays:
weights (M,), means (M, p), covariances (M, p, p). Equation numbers refer to
the Lab 6 page.
"""
import numpy as np

EPS = 1e-6  # Step 7: eps * I added to each covariance after the M-step


# ---------------------------------------------------------------- helpers
def logsumexp(a, axis):
    """log(sum(exp(a))) along axis, stable: subtract the max first."""
    a_max = np.max(a, axis=axis, keepdims=True)
    out = a_max + np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def component_log_densities(Y, means, covariances):
    """log p(y_n | theta_m) of equation (1), shape (N, M), via Cholesky."""
    Y = np.asarray(Y, dtype=np.float64)
    N, p = Y.shape
    M = means.shape[0]
    out = np.empty((N, M))
    for m in range(M):
        L = np.linalg.cholesky(covariances[m])            # R_m = L L^t
        z = np.linalg.solve(L, (Y - means[m]).T)          # (p, N); |z|^2 = quad form
        quad = np.sum(z * z, axis=0)
        log_det = 2.0 * np.sum(np.log(np.diag(L)))
        out[:, m] = -0.5 * (p * np.log(2 * np.pi) + log_det + quad)
    return out


def _log_joint(Y, weights, means, covariances):
    """A[n, m] = log pi_m + log p(y_n | theta_m), the log numerator of (6)."""
    return np.log(weights)[None, :] + component_log_densities(Y, means, covariances)


def num_parameters(M, p):
    """L(M) of equation (13)."""
    return M * (1 + p + (p + 1) * p // 2) - 1


def mdl_penalty(M, N, p):
    """(1/2) L(M) log(N p), the second term of equation (12)."""
    return 0.5 * num_parameters(M, p) * np.log(N * p)


# ---------------------------------------------------------------- 1. e_step
def e_step(Y, weights, means, covariances):
    """Posterior class probabilities P[n, m] of equation (6), log domain."""
    A = _log_joint(Y, weights, means, covariances)
    return np.exp(A - logsumexp(A, axis=1)[:, None])


# ---------------------------------------------------------------- 2. m_step
def m_step(Y, P):
    """Expected statistics (7) and updated parameters (8), plus EPS * I."""
    Y = np.asarray(Y, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    N, p = Y.shape
    N_bar = P.sum(axis=0)                                 # (M,)
    b_bar = P.T @ Y                                       # (M, p)
    S_bar = np.einsum("nm,ni,nj->mij", P, Y, Y)           # (M, p, p)
    weights = N_bar / N
    means = b_bar / N_bar[:, None]
    covariances = (S_bar / N_bar[:, None, None]
                   - np.einsum("mi,mj->mij", b_bar, b_bar) / (N_bar ** 2)[:, None, None])
    covariances = 0.5 * (covariances + np.transpose(covariances, (0, 2, 1)))  # exact symmetry
    covariances = covariances + EPS * np.eye(p)[None, :, :]
    return weights, means, covariances


# ---------------------------------------------------------------- 3. log_likelihood
def log_likelihood(Y, weights, means, covariances):
    """Log likelihood of equation (3), via log-sum-exp."""
    A = _log_joint(Y, weights, means, covariances)
    return float(np.sum(logsumexp(A, axis=1)))


# ---------------------------------------------------------------- 4. run_em
def run_em(Y, weights, means, covariances, num_iterations):
    """num_iterations of e_step then m_step; log likelihood recorded at the
    start and after every iteration (num_iterations + 1 values)."""
    weights = np.array(weights, dtype=np.float64)
    means = np.array(means, dtype=np.float64)
    covariances = np.array(covariances, dtype=np.float64)
    lls = [log_likelihood(Y, weights, means, covariances)]
    for _ in range(num_iterations):
        P = e_step(Y, weights, means, covariances)
        weights, means, covariances = m_step(Y, P)
        lls.append(log_likelihood(Y, weights, means, covariances))
    return weights, means, covariances, lls


# ---------------------------------------------------------------- 5. mdl
def mdl(Y, weights, means, covariances):
    """MDL of equations (12) and (13)."""
    N, p = np.shape(Y)
    return -log_likelihood(Y, weights, means, covariances) + float(mdl_penalty(len(weights), N, p))


# ---------------------------------------------------------------- 6. merge_closest
def merge_pair(weights, means, covariances, l, m):
    """Merged parameters of equations (15) and (16) for components l and m."""
    pi = weights[l] + weights[m]
    mu = (weights[l] * means[l] + weights[m] * means[m]) / pi
    dl = means[l] - mu
    dm = means[m] - mu
    R = (weights[l] * (covariances[l] + np.outer(dl, dl))
         + weights[m] * (covariances[m] + np.outer(dm, dm))) / pi
    return pi, mu, R


def pair_distances(Y, weights, means, covariances):
    """Matrix D[l, m] = d(l, m) of equation (14) for l < m (inf elsewhere)."""
    N = np.shape(Y)[0]
    M = len(weights)
    logdet = np.array([np.linalg.slogdet(R)[1] for R in covariances])
    D = np.full((M, M), np.inf)
    for l in range(M):
        for m in range(l + 1, M):
            _, _, R = merge_pair(weights, means, covariances, l, m)
            ld = np.linalg.slogdet(R)[1]
            D[l, m] = (N * weights[l] / 2) * (ld - logdet[l]) + (N * weights[m] / 2) * (ld - logdet[m])
    return D


def closest_pair(Y, weights, means, covariances):
    """(l, m) minimizing (14); ties go to the first pair in (l, m) order."""
    D = pair_distances(Y, weights, means, covariances)
    l, m = np.unravel_index(np.argmin(D), D.shape)  # argmin returns first minimum in row-major order
    return int(l), int(m)


def merge_closest(Y, weights, means, covariances):
    """Merge the closest pair (14) using (15)-(16); returns order M-1 params.
    The merged component goes to index l, component m is removed."""
    weights = np.asarray(weights, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    covariances = np.asarray(covariances, dtype=np.float64)
    if len(weights) < 2:
        raise ValueError("merge_closest needs M >= 2")
    l, m = closest_pair(Y, weights, means, covariances)
    pi, mu, R = merge_pair(weights, means, covariances, l, m)
    new_w, new_mu, new_R = weights.copy(), means.copy(), covariances.copy()
    new_w[l], new_mu[l], new_R[l] = pi, mu, R
    keep = [j for j in range(len(weights)) if j != m]
    return new_w[keep], new_mu[keep], new_R[keep]


# ---------------------------------------------------------------- 7. estimate_order
def estimate_order(Y, max_order, initial_means, num_iterations):
    """Order estimation by merging (Step 10). See D10 spec for the return dict."""
    N, p = np.shape(Y)
    weights = np.full(max_order, 1.0 / max_order)
    means = np.array(initial_means, dtype=np.float64).reshape(max_order, p)
    covariances = np.tile(np.eye(p), (max_order, 1, 1))

    result = {"orders": list(range(max_order, 0, -1)), "mdl": {}, "params": {},
              "log_likelihoods": {}, "merged_pair": {}, "history": []}
    cum = 0
    for M in result["orders"]:
        weights, means, covariances, lls = run_em(Y, weights, means, covariances, num_iterations)
        pen = float(mdl_penalty(M, N, p))
        for k in range(1, num_iterations + 1):
            cum += 1
            result["history"].append({"cum_iter": cum, "M": M, "mdl": -lls[k] + pen, "kind": "em"})
        result["mdl"][M] = mdl(Y, weights, means, covariances)
        result["params"][M] = (weights.copy(), means.copy(), covariances.copy())
        result["log_likelihoods"][M] = lls
        if M > 1:
            result["merged_pair"][M] = closest_pair(Y, weights, means, covariances)
            weights, means, covariances = merge_closest(Y, weights, means, covariances)
            result["history"].append({"cum_iter": cum, "M": M - 1,
                                      "mdl": mdl(Y, weights, means, covariances), "kind": "merge"})
    result["M_hat"] = min(result["orders"], key=lambda M: (result["mdl"][M], M))
    return result
