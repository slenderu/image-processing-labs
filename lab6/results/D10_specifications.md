# D10 — Specifications of the three order-estimation functions

> **AI-generated draft** (Claude, Opus 5.5), written before any code, for the
> student to review. It uses the conventions of D3: `Y` `(N, p)`, `weights`
> `(M,)`, `means` `(M, p)`, `covariances` `(M, p, p)`, inputs read-only, all
> returned arrays new float64. Any revisions are listed under "Revisions" at
> the end and are never edited into the original text.

---

## 5. `mdl(Y, weights, means, covariances)`

**What it does.** Evaluates the minimum description length criterion of
equation (12),
`MDL = -log_likelihood(Y, weights, means, covariances) + (1/2) L(M) log(N p)`,
where `N, p = Y.shape`, `M = len(weights)`, `log` is the natural log, and `L(M)`
is the parameter count of equation (13),
`L(M) = M (1 + p + p(p+1)/2) - 1`.
For `p = 2` this gives `L(M) = 6M - 1`. It reuses `log_likelihood` from D3.

**Arguments.** As in `log_likelihood` (D3 §3).

**Returns.** A Python `float`, the MDL value.

**Invariants**

1. `mdl - (-log_likelihood) == 0.5 * L(M) * log(N p)`, and this difference
   does not depend on the parameter values (only on `M`, `N`, `p`).
2. For the data of this lab (`N = 500`, `p = 2`), the penalty is
   `0.5 (6M - 1) log(1000)`. Each extra component adds `3 log(1000) ≈ 20.72`.

---

## 6. `merge_closest(Y, weights, means, covariances)`

**What it does.** Reduces the order from `M` to `M - 1` by merging the closest
pair of components.

1. For every unordered pair `l < m`, it forms the merged component of equations
   (15) and (16):
   `pi_(l,m) = pi_l + pi_m`,
   `mu_(l,m) = (pi_l mu_l + pi_m mu_m) / (pi_l + pi_m)`,
   `R_(l,m) = [pi_l (R_l + d_l d_l^t) + pi_m (R_m + d_m d_m^t)] / (pi_l + pi_m)`,
   with `d_l = mu_l - mu_(l,m)` and `d_m = mu_m - mu_(l,m)`.
2. It evaluates the distance of equation (14),
   `d(l,m) = (N pi_l / 2) log(|R_(l,m)| / |R_l|) + (N pi_m / 2) log(|R_(l,m)| / |R_m|)`,
   with `N = Y.shape[0]`. Log-determinants come from `np.linalg.slogdet`.
   `Y` is used only for `N`.
3. It picks the pair with the smallest `d`. A tie goes to the first pair in
   lexicographic `(l, m)` order.
4. It returns the `M - 1` components: the merged component sits at index `l`
   (the smaller index), component `m` is removed, and all other components
   keep their parameters and relative order. No `eps * I` is added, because
   `R_(l,m)` is already positive definite (a positive combination of positive
   definite and positive semidefinite matrices).

**Arguments.** As in `log_likelihood`, with `M >= 2`.

**Returns** the tuple `(weights, means, covariances)` of shapes `(M-1,)`,
`(M-1, p)`, `(M-1, p, p)`.

**Invariants**

1. The output shapes are `(M-1,)`, `(M-1, p)`, `(M-1, p, p)`, and the weights
   still sum to 1.
2. The merged component preserves the pair's total weight, mean, and second
   moment: `pi_(l,m) mu_(l,m) = pi_l mu_l + pi_m mu_m`, and
   `pi_(l,m) (R_(l,m) + mu_(l,m) mu_(l,m)^t) = sum over j in {l, m} of pi_j (R_j + mu_j mu_j^t)`.
3. `d(l, m) >= 0` for every pair (up to rounding). The merged covariance has a
   determinant at least as large as each part's, because merging only adds
   spread.
4. If two components are identical, their `d` is 0 and they are the pair that
   is merged.
5. The `M - 2` unmerged components are bit-for-bit unchanged.

---

## 7. `estimate_order(Y, max_order, initial_means, num_iterations)`

**What it does.** The order-estimation-by-merging loop of Step 10.

* Initialization at `M = max_order`: `weights = 1/max_order` for every component,
  `covariances[m] = I` (`p x p`) for every `m`, and `means = initial_means`.
* For `M = max_order, max_order - 1, ..., 1`:
  1. `run_em(Y, current params, num_iterations)` gives `theta*(M)` and its log
     likelihoods.
  2. Record `MDL(M) = mdl(Y, theta*(M))`, and record the per-iteration MDL
     values `-log_likelihoods[k] + (1/2) L(M) log(Np)` for
     `k = 1 .. num_iterations` (after each EM iteration).
  3. If `M > 1`: `merge_closest(Y, theta*(M))` gives the start for order
     `M - 1`. Record the MDL of the merged parameters (an order `M - 1` model)
     at the same cumulative iteration count as the last EM iteration of order
     `M`. This is the second point of the merge step in D11.
* `M_hat` is the `M` with the smallest `MDL(M)`. A tie goes to the smaller `M`.

**Arguments**

| name | shape / type | meaning |
|---|---|---|
| `Y` | `(N, p)` | data |
| `max_order` | `int >= 1` | starting number of components `M_o` |
| `initial_means` | `(max_order, p)` | initial means for order `M_o` |
| `num_iterations` | `int >= 1` | EM iterations per order |

**Returns** a `dict` with these keys:

| key | type | meaning |
|---|---|---|
| `"orders"` | list of int | `[max_order, ..., 1]` |
| `"mdl"` | dict `M -> float` | `MDL(M)` after EM at order `M` |
| `"params"` | dict `M -> (weights, means, covariances)` | `theta*(M)` |
| `"log_likelihoods"` | dict `M -> list` | the `run_em` list at order `M` (length `num_iterations + 1`) |
| `"merged_pair"` | dict `M -> (l, m)` | the pair merged when going from `M` to `M - 1` (for `M >= 2`) |
| `"history"` | list of dict | one entry per plotted D11 point, in order, with fields `cum_iter` (int, cumulative EM iterations so far), `M` (order of the model evaluated), `mdl` (float), and `kind` (`"em"` or `"merge"`) |
| `"M_hat"` | int | the selected order |

**Invariants**

1. `len(history) == max_order * num_iterations + (max_order - 1)`. The
   `cum_iter` values run from 1 to `max_order * num_iterations`, and each merge
   entry repeats the `cum_iter` of the EM entry just before it.
2. Within each order, the `"em"` MDL values are nonincreasing (to rounding
   level), because the penalty is constant at fixed `M` and EM does not
   decrease the likelihood.
3. `mdl[M]` equals the last `"em"` history value for order `M`.
4. The returned `params[M]` arrays have `M` components each.
5. It is deterministic: the same inputs give the same output. The true labels
   are never used.

---

## Revisions

_(Added after implementation and the checks. AI-generated, for the student to review.)_

All three functions passed their invariant checks on the first run
(`D4_checks.md`, last three entries). One gap in the spec showed up while the
code was being written:

* **R3 — `merge_closest` / `estimate_order`: which pair was merged?** The spec
  of `estimate_order` promised a `"merged_pair"` output, but `merge_closest`
  has a fixed signature that returns only the new parameters, so nothing in the
  spec said where that pair comes from. The fix keeps the given signature and
  splits `merge_closest` into three helpers. `pair_distances` builds the matrix
  of `d(l, m)` from (14) for `l < m`. `closest_pair` returns the `(l, m)` with
  the smallest `d`. `merge_pair` returns the merged `(pi, mu, R)` from (15)–(16).
  `merge_closest` calls `closest_pair`, then `merge_pair`, and `estimate_order`
  calls `closest_pair` itself to record the pair. The spec should list these
  helpers and say that `estimate_order` gets the pair from `closest_pair`.
