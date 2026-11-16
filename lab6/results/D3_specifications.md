# D3 — Specifications of the four EM functions

> **AI-generated draft** (Claude, Opus 5.5), written before any code, for the
> student to review. Equation numbers refer to the Lab 6 page. Any revisions
> made after implementation or a failed check are listed at the end under
> "Revisions" and are never edited into the original text.

Shared conventions for all four functions

* `N` is the number of samples, `p` the dimension, `M` the number of components.
* `Y` is a float array of shape `(N, p)`. Row `n` is the sample `y_n`.
* The parameter vector theta is held as three arrays:
  `weights` of shape `(M,)` (the `pi_m`), `means` of shape `(M, p)` (row `m` is
  `mu_m`), and `covariances` of shape `(M, p, p)` (slice `m` is `R_m`).
* All inputs are read-only. No function changes its arguments in place, and all
  return new float64 arrays.
* The component Gaussian log density (log of equation (1)) is
  `log p(y_n|theta_m) = -(p/2) log(2 pi) - (1/2) log|R_m| - (1/2) (y_n-mu_m)^t R_m^{-1} (y_n-mu_m)`.
  Both `e_step` and `log_likelihood` evaluate it this way, in the log domain,
  and never form `p(y_n|theta_m)` itself. The quadratic form and `log|R_m|`
  come from a Cholesky factorization of `R_m`, so `R_m` must be symmetric
  positive definite.
* `logsumexp(a, axis)` means `max(a) + log(sum(exp(a - max(a))))` along `axis`.
  The maximum is subtracted first, so the result is finite whenever at least one
  entry is finite.

---

## 1. `e_step(Y, weights, means, covariances)`

**What it does.** The E-step. It computes the posterior class probabilities
(soft assignments) `P[n, m] = P{X_n = m | Y = y, theta}` of equation (6). It
works in the log domain:
`A[n, m] = log(weights[m]) + log p(y_n | theta_m)` (log of the numerator of (6)),
then `P[n, m] = exp(A[n, m] - logsumexp(A[n, :]))`. This is the same as (6), but
it cannot divide 0 by 0 when every `p(y_n|theta_m)` underflows.

**Arguments**

| name | shape | meaning |
|---|---|---|
| `Y` | `(N, p)` | data, one sample per row |
| `weights` | `(M,)` | mixture weights `pi_m`, all `> 0`, summing to 1 |
| `means` | `(M, p)` | component means `mu_m` |
| `covariances` | `(M, p, p)` | component covariances `R_m`, each symmetric positive definite |

**Returns.** `P`, float array of shape `(N, M)`. `P[n, m]` is the posterior
probability that sample `n` came from component `m`.

**Invariants**

1. `P.shape == (N, M)` and every entry is finite (no NaN, no inf).
2. `0 <= P[n, m] <= 1` for all `n, m`.
3. Every row sums to one: `|sum_m P[n, m] - 1| <= 1e-12`. This includes a
   sample far from every mean (for example `y = (1000, 1000)`), where each
   `p(y_n|theta_m)` underflows to 0 in direct evaluation.
4. If `M == 1`, every entry of `P` equals 1.

---

## 2. `m_step(Y, P)`

**What it does.** The M-step. It computes the expected sufficient statistics of
equation (7),
`Nbar_m = sum_n P[n,m]`, `bbar_m = sum_n P[n,m] y_n`,
`Sbar_m = sum_n P[n,m] y_n y_n^t`,
and from them the updated parameters of equation (8):
`pi_m = Nbar_m / N`, `mu_m = bbar_m / Nbar_m`,
`R_m = Sbar_m / Nbar_m - bbar_m bbar_m^t / Nbar_m^2`.
Then it adds `eps * I` with `eps = 1e-6` to every `R_m` (Step 7 requirement).
It does not need the old parameters.

**Arguments**

| name | shape | meaning |
|---|---|---|
| `Y` | `(N, p)` | data |
| `P` | `(N, M)` | soft assignments, entries in `[0, 1]`, each row summing to 1, as returned by `e_step` (or hard 0/1 assignments) |

Precondition: every column of `P` has a positive sum (`Nbar_m > 0`). The function
does not handle an empty component.

**Returns** the tuple `(weights, means, covariances)` with shapes `(M,)`,
`(M, p)`, `(M, p, p)`, defined as above.

**Invariants**

1. `weights.sum() == 1` to within `1e-12`, and every weight is `> 0`.
2. Every `covariances[m]` is symmetric (to within `1e-12`) and positive definite,
   with smallest eigenvalue `>= eps` up to rounding.
3. **Hard-assignment check (Step 5).** If `P[n, m] = delta(x_n - m)` for labels
   `x`, the output equals the labeled ML estimates (5): class fraction
   `N_m / N`, class sample mean, and class sample covariance with divisor `N_m`
   (not `N_m - 1`), plus `eps * I`. Agreement to about `1e-12`.

---

## 3. `log_likelihood(Y, weights, means, covariances)`

**What it does.** Evaluates the log likelihood of equation (3),
`sum_n log( sum_m pi_m p(y_n|theta_m) )`, as
`sum_n logsumexp_m( log(weights[m]) + log p(y_n|theta_m) )`, using the same
log-domain component log density as `e_step`.

**Arguments.** `Y` `(N, p)`, `weights` `(M,)`, `means` `(M, p)`, `covariances`
`(M, p, p)`, with the same meanings and conditions as in `e_step`.

**Returns.** A Python `float`: the log likelihood (natural log). The *cost* used
in the plots is its negative.

**Invariants**

1. The result is finite, even when some samples are far from every mean.
2. For `M = 1` (weights `[1.0]`) it equals the directly evaluated sum of
   Gaussian log densities `sum_n log N(y_n; mu_0, R_0)`, computed separately
   with `np.linalg.inv` and `np.linalg.det`, to within about `1e-9` relative
   error.
3. Permuting the components (the same permutation on all three arrays) does
   not change the value.

---

## 4. `run_em(Y, weights, means, covariances, num_iterations)`

**What it does.** Runs EM from the given initial parameters. It records
`log_likelihood` at the initial parameters, then repeats `num_iterations`
times: `P = e_step(Y, current params)`, `params = m_step(Y, P)`, and records
`log_likelihood` at the new params. This is exactly the pseudocode body given in
Step 6. It has no early stopping and no randomness.

**Arguments**

| name | shape / type | meaning |
|---|---|---|
| `Y` | `(N, p)` | data |
| `weights` | `(M,)` | initial weights |
| `means` | `(M, p)` | initial means |
| `covariances` | `(M, p, p)` | initial covariances (symmetric positive definite) |
| `num_iterations` | `int >= 0` | number of E-step + M-step pairs |

**Returns** the tuple `(weights, means, covariances, log_likelihoods)`:
the final parameters, with shapes `(M,)`, `(M, p)`, `(M, p, p)`, and a Python
list of `num_iterations + 1` floats. `log_likelihoods[0]` is at the
initialization, and `log_likelihoods[k]` is after iteration `k`, for
`k = 1 .. num_iterations`. With `num_iterations = 0` it returns the inputs
(copied) and a one-element list.

**Invariants**

1. `len(log_likelihoods) == num_iterations + 1`.
2. EM monotonicity: `log_likelihoods[k] - log_likelihoods[k-1] >= -tol`
   for every `k`, where the tolerance is rounding level (about `1e-9 * |value|`).
   The `eps * I` term is a tiny perturbation of the exact M-step, so a decrease
   on the order of `eps` times the number of points is the most that it could
   ever explain.
3. Starting at the true parameters of Step 4, the parameters after
   `num_iterations` stay close to the truth (they move to the nearby ML
   estimate, which differs from the truth only by sampling error).
4. The returned parameters satisfy the `m_step` invariants 1–2 (if
   `num_iterations >= 1`).

---

## Revisions

_(Added after implementation and the Step 7 checks. AI-generated, for the student to review.)_

No Step 7 check failed on the first run (see `D4_checks.md`), so no correction
to the behavior of any function was needed. Reading the code against the spec
turned up two places where the spec was less precise than the code:

* **R1 — `m_step`, symmetry.** The code averages each `R_m` with its
  transpose, `R_m <- (R_m + R_m^t)/2`, *before* adding `eps * I`, so the
  output is exactly symmetric. Invariant 2 ("symmetric to within 1e-12") did not
  say how symmetry is ensured. Without this line, rounding in the sum of outer
  products could leave asymmetry at the 1e-16 level, which would still pass
  invariant 2. This line is a safeguard and does not change any result at the
  printed precision. The spec should say: "The returned `R_m` is exactly
  symmetric (symmetrized before `eps * I` is added)."
* **R2 — `run_em`, monotonicity tolerance.** The spec gave the tolerance as
  "about `1e-9 * |value|`" and then speculated about how much `eps` could
  explain. The code uses exactly `1e-9 * |log likelihood|` (about 2e-6 here),
  and the speculative sentence about `eps` should be dropped. The measured
  largest decrease was exactly 0 in all 15 EM runs of the lab.
