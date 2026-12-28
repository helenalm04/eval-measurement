"""Which responses to rate next: a Gaussian picture of the posterior, and a greedy
design on it (docs/design.md)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from evalmeasure.data import rating_to_100
from evalmeasure.model import Posterior, draw_ratings, rating_information, system_means

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Linearised:
    """The posterior through a Gaussian lens.

    A system's level psi_s = theta_s + zeta_s is where it sits on my rating scale. One
    rating of response r is, roughly, a reading of psi_s plus an offset c_r = q_r - theta_s
    plus rating noise, so it tells me about psi_s with precision `weight[r]`."""

    cov: Array  # (S, S) posterior covariance of psi
    slope: Array  # (S,) d(system score, 0-100) / d psi_s
    weight: Array  # (n,) 1 / (1 / I_r + Var(c_r))
    system_idx: NDArray[np.int64]


def linearise(post: Posterior) -> Linearised:
    d = post.data
    n_sys = len(d.systems)
    psi = post.flat("theta") + post.flat("zeta")
    cov: Array = np.atleast_2d(np.cov(psi, rowvar=False))

    theta, zeta, cut = post.thinned("theta"), post.thinned("zeta"), post.thinned("cut")
    q = post.q_flat()
    latent = q + zeta[:, d.system_idx]
    # Fisher information of one rating about its latent mean, averaged over the posterior
    info = np.mean([rating_information(latent[t], cut[t]) for t in range(len(q))], axis=0)
    offset_var = (q - theta[:, d.system_idx]).var(axis=0)
    with np.errstate(divide="ignore"):
        weight = 1.0 / (1.0 / info + offset_var)

    # the score is 25 sum_j Phi(q + zeta - gamma_j) averaged over items, so its slope in
    # psi is 25 sum_j phi(q + zeta - gamma_j) averaged the same way
    z = latent[..., None] - cut[:, None, :]
    dens = 25.0 * (np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)).sum(axis=-1)
    slope = system_means(dens.mean(axis=0), d.system_idx, n_sys)
    return Linearised(cov=cov, slope=slope, weight=weight, system_idx=d.system_idx)


def score_variance(lin: Linearised, target: Array) -> float:
    """Sum over the target systems of the (linearised) variance of their scores."""
    return float(np.sum(target * lin.slope**2 * np.diag(lin.cov)))


def greedy(lin: Linearised, k: int, available: NDArray[np.bool_], target: Array) -> list[int]:
    """Pick k responses one at a time, each time the one that most reduces
    `score_variance`. `target` weights the systems (0 = don't care about it).

    Rating r updates the covariance by a rank-one step, cov - w c c' / (1 + w c_s) with
    c the s-th column, so the reduction in sum_t J_t^2 cov_tt is w sum_t J_t^2 c_t^2 /
    (1 + w c_s). It doesn't depend on the rating itself, so a batch can be planned at once."""
    cov = lin.cov.copy()
    w, sys = lin.weight, lin.system_idx
    j2 = target * lin.slope**2
    free = available.copy()
    out: list[int] = []
    for _ in range(k):
        v = j2 @ cov**2
        gain = np.where(free, w * v[sys] / (1.0 + w * cov[sys, sys]), -np.inf)
        r = int(np.argmax(gain))
        if not np.isfinite(gain[r]):
            break
        col = cov[:, sys[r]].copy()
        cov -= np.outer(col, col) * (w[r] / (1.0 + w[r] * col[sys[r]]))
        free[r] = False
        out.append(r)
    return out


def predict_means(
    post: Posterior,
    rows: dict[int, NDArray[np.int64]],
    y: NDArray[np.int64],
    revealed: NDArray[np.bool_],
    rng: np.random.Generator,
) -> dict[int, Array]:
    """Draws of my mean rating (0-100) over each system's `rows`: the ratings I've
    revealed as they are, the others simulated from the posterior."""
    q, zeta, cut = post.q_flat(), post.thinned("zeta"), post.thinned("cut")
    out = {}
    for s, r in rows.items():
        sim = draw_ratings(rng, q[:, r] + zeta[:, s : s + 1], cut)
        values = np.where(revealed[r], y[r], sim).astype(np.float64)
        out[s] = rating_to_100(values).mean(axis=1)
    return out
