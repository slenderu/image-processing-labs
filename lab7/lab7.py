"""Lab 7: Stochastic Sampling.  Functions only; experiments are in run_lab7.py.

Conventions used throughout
---------------------------
* Images are (H, W) float64 tensors on the CPU.
* Neighborhood: the 8-point neighborhood of Lab 3 with the fixed 3 x 3
  array g (1/6 for the 4 nearest neighbors, 1/12 for the diagonals).
* Boundary: free (zero-padded) boundary.  A neighbor that falls outside
  the image does not exist, so it contributes neither to the neighbor sum
  nor to c_s.  Interior pixels have c_s = 1, side pixels 2/3 and corner
  pixels 5/12, exactly as in Lab 3.
* Four-color updates: color k = 2 * (row % 2) + (col % 2), i.e. the
  pattern 0 1 / 2 3.  Pixels of one color are never 8-neighbors, so a
  whole color class is updated in one array operation.  All randomness
  comes from torch's global generator, so the caller fixes the seed.
"""
import torch
import torch.nn.functional as F


G = torch.tensor([[1 / 12, 1 / 6, 1 / 12],
                  [1 / 6,  0.0,  1 / 6],
                  [1 / 12, 1 / 6, 1 / 12]], dtype=torch.float64)

# (row offset, col offset) of the 8 neighbors and the matching g weights.
OFFSETS = [(-1, -1), (-1, 0), (-1, 1),
           (0, -1),           (0, 1),
           (1, -1),  (1, 0),  (1, 1)]
WEIGHTS = [1 / 12, 1 / 6, 1 / 12,
           1 / 6,         1 / 6,
           1 / 12, 1 / 6, 1 / 12]

# Top-left pixel of each color class: color 2*a + b holds x[a::2, b::2].
COLORS = [(0, 0), (0, 1), (1, 0), (1, 1)]


def neighbor_stats(x):
    """Return the neighbor sums and neighbor weights of the GMRF prior.

    Uses the fixed 3 x 3 array g and the 8-point neighborhood of Lab 3,
    with zero padding, so that pixels on the boundary have fewer
    neighbors.

    x        (H, W) float64 tensor
    returns  (nbr_sum, c), each (H, W) float64, where
             nbr_sum[s] = sum over r in ds of g[s-r] x[r]
             c[s]       = sum over r in ds of g[s-r]
    """
    g = G.to(x)[None, None]
    nbr_sum = F.conv2d(x[None, None], g, padding=1)[0, 0]
    c = F.conv2d(torch.ones_like(x)[None, None], g, padding=1)[0, 0]
    return nbr_sum, c


def gibbs_sweep_gmrf(x, sigma_x):
    """Run one Gibbs sweep for the GMRF prior of equation (1).

    Updates all four color classes in turn, each as one array operation,
    drawing each pixel from the conditional of equation (2):
    x_s ~ N(nbr_sum_s / c_s, sigma_x^2 / c_s).

    x        (H, W) float64 tensor, the current sample
    sigma_x  float
    returns  (H, W) float64 tensor, the sample after one sweep
    """
    x = x.clone()
    for a, b in COLORS:
        nbr_sum, c = neighbor_stats(x)
        mu = nbr_sum[a::2, b::2] / c[a::2, b::2]
        sd = sigma_x / torch.sqrt(c[a::2, b::2])
        x[a::2, b::2] = mu + sd * torch.randn_like(mu)
    return x


def gmrf_energy(x, sigma_x):
    """Return the GMRF energy u(x) of equation (1).

    u(x) = (1 / (2 sigma_x^2)) * sum over unordered pairs {s, r} of
    g[s-r] (x_s - x_r)^2, computed as (1 / (2 sigma_x^2)) x^t (c x - nbr_sum)
    with the same free boundary as neighbor_stats.

    x        (H, W) float64 tensor
    sigma_x  float
    returns  float, the energy
    """
    nbr_sum, c = neighbor_stats(x)
    return (0.5 * (x * (c * x - nbr_sum)).sum() / sigma_x ** 2).item()


def _shift(x):
    """Return the 8 neighbor values of every pixel and their validity mask.

    Plane i holds x[s + OFFSETS[i]], with 0 where that neighbor falls
    outside the image, and valid[i] is False there.

    x        (H, W) float64 tensor
    returns  (nbrs, valid), each (8, H, W), float64 and bool
    """
    H, W = x.shape
    xp = F.pad(x[None, None], (1, 1, 1, 1))[0, 0]
    inside = F.pad(torch.ones_like(x)[None, None], (1, 1, 1, 1))[0, 0] > 0
    nbrs = torch.stack([xp[1 + di:1 + di + H, 1 + dj:1 + dj + W] for di, dj in OFFSETS])
    valid = torch.stack([inside[1 + di:1 + di + H, 1 + dj:1 + dj + W] for di, dj in OFFSETS])
    return nbrs, valid


def qggmrf_rho(delta, sigma_x, p, q, T):
    """Return the QGGMRF potential of equation (4), elementwise.

    rho(D) = |D|^p / (p sigma_x^p) * |D/(T sigma_x)|^(q-p)
                                     / (1 + |D/(T sigma_x)|^(q-p)).
    With q > p (the lab uses q = 2, p = 1.2) every power is positive, so
    rho is finite everywhere and rho(0) = 0.

    delta    float64 tensor of any shape
    sigma_x, p, q, T  float
    returns  float64 tensor of the same shape
    """
    a = delta.abs()
    r = (a / (T * sigma_x)) ** (q - p)
    return a ** p / (p * sigma_x ** p) * r / (1 + r)


def qggmrf_energy(x, sigma_x, p, q, T):
    """Return the QGGMRF energy u(x) of equation (3).

    Sum over unordered neighbor pairs {s, r} inside the image of
    g[s-r] rho(x_s - x_r).  Each pair appears twice among the 8 offsets,
    hence the factor 1/2.

    x        (H, W) float64 tensor
    sigma_x, p, q, T  float
    returns  float, the energy
    """
    nbrs, valid = _shift(x)
    b = torch.tensor(WEIGHTS, dtype=x.dtype)[:, None, None]
    pot = torch.where(valid, qggmrf_rho(x[None] - nbrs, sigma_x, p, q, T), 0.0)
    return (0.5 * (b * pot).sum()).item()


def qggmrf_delta_energy(x, w, sigma_x, p, q, T):
    """Return the per-pixel energy change of equation (7).

    Computes, for every pixel s at once, the change in the QGGMRF energy
    of equation (3) that would result from replacing x[s] by w[s] with
    every other pixel held at its value in x.  Neighbors outside the
    image do not exist and contribute nothing.

    x, w     (H, W) float64 tensors, current and proposed values
    sigma_x, p, q, T  float, QGGMRF parameters
    returns  (H, W) float64 tensor
    """
    nbrs, valid = _shift(x)
    b = torch.tensor(WEIGHTS, dtype=x.dtype)[:, None, None]
    d = (qggmrf_rho(w[None] - nbrs, sigma_x, p, q, T)
         - qggmrf_rho(x[None] - nbrs, sigma_x, p, q, T))
    return (b * torch.where(valid, d, 0.0)).sum(0)


def metropolis_sweep_qggmrf(x, sigma_x, p, q, T, sigma_prop):
    """Run one coordinatewise Metropolis sweep for the QGGMRF prior.

    Updates all four color classes in turn.  For each class, proposes
    with equation (5), scores with equation (7), and accepts with
    equation (6): accept where log(U) < -Delta E, U ~ Uniform(0, 1).
    Pixels of other colors keep their values in the proposal.

    x           (H, W) float64 tensor, the current sample
    sigma_x, p, q, T  float, QGGMRF parameters
    sigma_prop  float, the standard deviation of the proposal
    returns     (x_new, accept_rate), the sample after one sweep and the
                fraction of the pixels whose proposal was accepted
    """
    x = x.clone()
    accepted = 0
    for a, b in COLORS:
        w = x.clone()
        sub = x[a::2, b::2]
        w[a::2, b::2] = sub + sigma_prop * torch.randn_like(sub)
        dE = qggmrf_delta_energy(x, w, sigma_x, p, q, T)[a::2, b::2]
        accept = torch.log(torch.rand_like(sub)) < -dE
        x[a::2, b::2] = torch.where(accept, w[a::2, b::2], sub)
        accepted += int(accept.sum())
    return x, accepted / x.numel()


def posterior_energy(x, y, sigma_w, sigma_x):
    """Return the denoising posterior energy u(x) of equation (8).

    x, y     (H, W) float64 tensors, the image and the noisy data
    sigma_w, sigma_x  float
    returns  float, ||y - x||^2 / (2 sigma_w^2) + GMRF energy of x
    """
    return ((y - x) ** 2).sum().item() / (2 * sigma_w ** 2) + gmrf_energy(x, sigma_x)


def gibbs_sweep_posterior(x, y, sigma_w, sigma_x):
    """Run one Gibbs sweep for the denoising posterior of equation (8).

    Updates all four color classes in turn, drawing each pixel from the
    conditional of equation (9).

    x        (H, W) float64 tensor, the current sample
    y        (H, W) float64 tensor, the noisy data
    sigma_w, sigma_x  float
    returns  (H, W) float64 tensor
    """
    x = x.clone()
    for a, b in COLORS:
        nbr_sum, c = neighbor_stats(x)
        prec = 1 / sigma_w ** 2 + c[a::2, b::2] / sigma_x ** 2
        mu = (y[a::2, b::2] / sigma_w ** 2 + nbr_sum[a::2, b::2] / sigma_x ** 2) / prec
        x[a::2, b::2] = mu + torch.randn_like(mu) / torch.sqrt(prec)
    return x


def posterior_statistics(y, sigma_w, sigma_x, num_burn, num_keep):
    """Sample the posterior and accumulate its first two moments.

    Starts the chain at x = y.  Runs num_burn sweeps and discards them,
    then runs num_keep more, accumulating the pixelwise mean and standard
    deviation over the kept sweeps (Welford's update; the standard
    deviation uses the 1/(num_keep - 1) normalization).

    y        (H, W) float64 tensor, the noisy data
    sigma_w, sigma_x  float
    num_burn, num_keep  int, sweep counts
    returns  (mean, std, energy_history), two (H, W) float64 tensors and
             a list of length num_burn + num_keep holding u(x) of
             equation (8) after every sweep
    """
    x = y.clone()
    mean = torch.zeros_like(y)
    m2 = torch.zeros_like(y)
    energy_history = []
    for k in range(num_burn + num_keep):
        x = gibbs_sweep_posterior(x, y, sigma_w, sigma_x)
        energy_history.append(posterior_energy(x, y, sigma_w, sigma_x))
        if k >= num_burn:
            n = k - num_burn + 1
            delta = x - mean
            mean = mean + delta / n
            m2 = m2 + delta * (x - mean)
    std = torch.sqrt(m2 / max(num_keep - 1, 1))
    return mean, std, energy_history
