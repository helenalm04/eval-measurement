"""MCMC tools that don't know about the model: a truncated normal sampler, R-hat and ESS.

R-hat and ESS follow Vehtari et al. (2021)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import log_ndtr, ndtri, ndtri_exp
from scipy.stats import rankdata


def truncnorm(
    rng: np.random.Generator,
    mean: ArrayLike,
    sd: ArrayLike,
    lo: ArrayLike,
    hi: ArrayLike,
) -> NDArray[np.float64]:
    """Draw from N(mean, sd^2) cut to [lo, hi], elementwise, by inverse CDF on the log scale."""
    m = np.asarray(mean, dtype=np.float64)
    s = np.asarray(sd, dtype=np.float64)
    a = (np.asarray(lo, dtype=np.float64) - m) / s
    b = (np.asarray(hi, dtype=np.float64) - m) / s
    a, b = np.broadcast_arrays(a, b)

    # Phi(x) for very negative x is tiny but stored fine, 1 - Phi(x) for large x rounds
    # to 0. So I flip an interval in the upper tail to the lower tail and work with log Phi.
    flip = a > -b
    a2 = np.where(flip, -b, a)
    b2 = np.where(flip, -a, b)

    log_pa = log_ndtr(a2)
    log_pb = log_ndtr(b2)
    u = rng.random(a2.shape)
    # log(Phi(a2) + u (Phi(b2) - Phi(a2))), written relative to Phi(b2)
    ratio = np.exp(log_pa - log_pb)
    log_p = log_pb + np.log(u + (1.0 - u) * ratio)
    z = np.clip(ndtri_exp(np.minimum(log_p, 0.0)), a2, b2)
    z = np.where(flip, -z, z)
    out: NDArray[np.float64] = m + s * z
    return out


def log_diff_ndtr(a: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """log(Phi(b) - Phi(a)) for a <= b, accurate in both tails."""
    a_ = np.asarray(a, dtype=np.float64)
    b_ = np.asarray(b, dtype=np.float64)
    flip = a_ > -b_
    lo = np.where(flip, -b_, a_)
    hi = np.where(flip, -a_, b_)
    log_hi = log_ndtr(hi)
    with np.errstate(divide="ignore"):
        out: NDArray[np.float64] = log_hi + np.log1p(-np.exp(log_ndtr(lo) - log_hi))
    return out


# The diagnostics below all take the draws of one scalar as an array of shape
# (chains, draws per chain).


def _split(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Cut each chain in half, so a chain that drifts shows up as two that disagree."""
    n = x.shape[1] // 2
    return np.concatenate([x[:, :n], x[:, -n:]], axis=0)


def _rank_normalise(x: NDArray[np.float64]) -> NDArray[np.float64]:
    r = rankdata(x, method="average").reshape(x.shape)
    z: NDArray[np.float64] = ndtri((r - 0.375) / (x.size + 0.25))
    return z


def _rhat_basic(x: NDArray[np.float64]) -> float:
    m, n = x.shape
    within = float(np.mean(np.var(x, axis=1, ddof=1)))
    if within == 0.0:
        return float("nan")
    between_over_n = float(np.var(np.mean(x, axis=1), ddof=1))
    var_plus = (n - 1) / n * within + between_over_n
    return float(np.sqrt(var_plus / within))


def split_rhat(x: NDArray[np.float64]) -> float:
    """The classic split R-hat (Gelman et al., BDA3), no rank normalisation."""
    return _rhat_basic(_split(np.asarray(x, dtype=np.float64)))


def rhat(x: NDArray[np.float64]) -> float:
    """Rank-normalised split R-hat, the larger of the bulk and the tail (|x - median|) versions."""
    x = np.asarray(x, dtype=np.float64)
    bulk = _rhat_basic(_rank_normalise(_split(x)))
    folded = np.abs(x - np.median(x))
    tail = _rhat_basic(_rank_normalise(_split(folded)))
    return max(bulk, tail)


def _autocorr(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Autocovariance of each chain at every lag, through the FFT (biased, divide by n)."""
    m, n = x.shape
    centred = x - x.mean(axis=1, keepdims=True)
    size = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(centred, n=size, axis=1)
    acov: NDArray[np.float64] = np.fft.irfft(f * np.conj(f), n=size, axis=1)[:, :n] / n
    return acov


def ess_basic(x: NDArray[np.float64]) -> float:
    """Effective sample size of the draws as given, pooling the chains."""
    x = np.asarray(x, dtype=np.float64)
    m, n = x.shape
    if n < 4:
        return float("nan")
    acov = _autocorr(x)
    within = float(np.mean(acov[:, 0])) * n / (n - 1)
    if within == 0.0:
        return float("nan")
    var_plus = within * (n - 1) / n
    if m > 1:
        var_plus += float(np.var(np.mean(x, axis=1), ddof=1))
    rho = 1.0 - (within - np.mean(acov, axis=0)) / var_plus
    rho[0] = 1.0

    # Geyer: sum pairs rho_{2k} + rho_{2k+1} while positive, never letting them grow
    total = 0.0
    prev = np.inf
    for k in range(0, n - 1, 2):
        pair = float(rho[k] + rho[k + 1])
        if pair <= 0.0:
            break
        pair = min(pair, prev)
        total += pair
        prev = pair
    tau = max(-1.0 + 2.0 * total, 1.0 / np.log10(m * n))
    return float(m * n / tau)


def ess_bulk(x: NDArray[np.float64]) -> float:
    """ESS for the centre of the distribution (means, medians)."""
    return ess_basic(_rank_normalise(_split(np.asarray(x, dtype=np.float64))))


def ess_tail(x: NDArray[np.float64]) -> float:
    """ESS for the 5% and 95% quantiles, the smaller of the two."""
    x = np.asarray(x, dtype=np.float64)
    q05, q95 = np.quantile(x, [0.05, 0.95])
    s = _split(x)
    return min(ess_basic((s <= q05).astype(np.float64)), ess_basic((s <= q95).astype(np.float64)))
