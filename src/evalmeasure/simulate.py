from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from evalmeasure.model import (
    BINARY,
    CEILING,
    FLOOR,
    INSIDE,
    N_CATEGORIES,
    ONE_SIDED,
    Content,
    ModelData,
    Posterior,
    Priors,
    correlation,
    cutpoints,
    draw_ratings,
)

# My harness's weights: language counts 3, non_empty 0.5, every other scorer 2.
# If the worst scorer on an item is below 0.5, the item score is capped at it.
HARNESS_WEIGHTS = {"language": 3.0, "non_empty": 0.5}
DEFAULT_WEIGHT = 2.0
GATE = 0.5


def harness_score(scores: NDArray[np.float64], scorers: tuple[str, ...]) -> NDArray[np.float64]:
    """The harness score of each row of an n x K scorer matrix (NaN = abstained)."""
    w = np.array([HARNESS_WEIGHTS.get(s, DEFAULT_WEIGHT) for s in scorers])
    seen = ~np.isnan(scores)
    x = np.where(seen, scores, 0.0)
    total = (seen * w).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (x * w).sum(axis=1) / total
    # the gate: the lowest scorer, if under 0.5, replaces the weighted mean
    worst = np.where(seen, scores, np.inf).min(axis=1)
    out = np.where(worst < GATE, worst, mean)
    out = np.where(total > 0, out, 0.5)  # every scorer abstained
    result: NDArray[np.float64] = out
    return result


@dataclass(frozen=True)
class Truth:
    """A full set of parameter values, plus the latent q they produced."""

    theta: NDArray[np.float64]
    mu_theta: float
    tau_theta: float
    beta: NDArray[np.float64]
    m: NDArray[np.float64]
    tau_beta: float
    sigma: float
    zeta: NDArray[np.float64]
    mu_zeta: float
    rho: float
    tau_zeta: float
    cut: NDArray[np.float64]
    a: NDArray[np.float64]
    lam: NDArray[np.float64]
    psi: NDArray[np.float64]
    q: NDArray[np.float64]
    eps: float = float("nan")  # the "gp" kernel, if there is one
    ell: float = float("nan")


def _inv_gamma(rng: np.random.Generator, prior: tuple[float, float]) -> float:
    return float(prior[1] / rng.gamma(prior[0]))


def draw_from_prior(
    template: ModelData, priors: Priors, content: Content, rng: np.random.Generator
) -> Truth:
    """Every parameter drawn from its prior, in the shape of `template`."""
    n_sys, k = len(template.systems), len(template.scorers)
    p = priors
    mu_theta = float(rng.normal(p.mu_theta_mean, p.mu_theta_sd))
    tau_theta = np.sqrt(_inv_gamma(rng, p.tau_theta))
    theta = rng.normal(mu_theta, tau_theta, n_sys)
    m = rng.normal(0.0, p.bucket_sd, len(template.buckets))
    tau_beta = np.sqrt(_inv_gamma(rng, p.tau_beta))
    beta = rng.normal(m[template.item_bucket], tau_beta)
    sigma = np.sqrt(_inv_gamma(rng, p.sigma))
    q = (
        theta[template.system_idx]
        + beta[template.item_idx]
        + sigma * rng.standard_normal(template.n)
    )

    mu_zeta = rho = tau_zeta = 0.0
    eps = ell = float("nan")
    zeta = np.zeros(n_sys)
    if content != "none":
        tau_zeta = np.sqrt(_inv_gamma(rng, p.tau_zeta))
        mu_zeta = float(rng.normal(0.0, p.mu_zeta_sd))
        rho = float(rng.normal(0.0, p.rho_sd))
        if content == "gp":
            eps = float(rng.beta(*p.eps))
            ell = float(np.exp(rng.normal(0.0, p.log_ell_sd)))
            corr = correlation(template.family, template.log_size, eps, ell)
            chol = np.linalg.cholesky(corr + 1e-12 * np.eye(n_sys))
            zeta = mu_zeta + rho * theta + tau_zeta * chol @ rng.standard_normal(n_sys)
        else:
            zeta = rng.normal(mu_zeta + rho * theta, tau_zeta)

    lam = np.abs(rng.normal(0.0, p.lam_sd, k))
    psi = np.where(template.binary, 1.0, np.sqrt(p.psi[1] / rng.gamma(p.psi[0], size=k)))
    return Truth(
        theta=theta,
        mu_theta=mu_theta,
        tau_theta=float(tau_theta),
        beta=beta,
        m=m,
        tau_beta=float(tau_beta),
        sigma=float(sigma),
        zeta=zeta,
        mu_zeta=mu_zeta,
        rho=rho,
        tau_zeta=float(tau_zeta),
        cut=cutpoints(rng.normal(0.0, p.log_gap_sd, N_CATEGORIES - 2)),
        a=rng.normal(0.0, p.a_sd, k),
        lam=lam,
        psi=psi,
        q=q,
        eps=eps,
        ell=ell,
    )


def truth_from_posterior(post: Posterior, rng: np.random.Generator) -> Truth:
    """Parameters at their posterior means from a real fit, with a fresh q."""
    d = post.data

    def mean(name: str) -> NDArray[np.float64]:
        out: NDArray[np.float64] = post.flat(name).mean(axis=0)
        return out

    theta, beta, sigma = mean("theta"), mean("beta"), float(mean("sigma"))
    q = theta[d.system_idx] + beta[d.item_idx] + sigma * rng.standard_normal(d.n)
    return Truth(
        theta=theta,
        mu_theta=float(mean("mu_theta")),
        tau_theta=float(mean("tau_theta")),
        beta=beta,
        m=mean("m"),
        tau_beta=float(mean("tau_beta")),
        sigma=sigma,
        zeta=mean("zeta"),
        mu_zeta=float(mean("mu_zeta")),
        rho=float(mean("rho")),
        tau_zeta=float(mean("tau_zeta")),
        cut=mean("cut"),
        a=mean("a"),
        lam=mean("lam"),
        psi=mean("psi"),
        q=q,
    )


def posterior_truths(post: Posterior, rng: np.random.Generator) -> list[Truth]:
    """One Truth per kept posterior draw, with q drawn again from theta + beta + noise.

    Redrawing q means the checks also test the system and item structure."""
    d = post.data
    names = ["theta", "beta", "sigma", "zeta", "cut", "a", "lam", "psi"]
    v = {name: post.thinned(name) for name in names}
    out = []
    for t in range(len(v["sigma"])):
        theta, beta, sigma = v["theta"][t], v["beta"][t], float(v["sigma"][t])
        q = theta[d.system_idx] + beta[d.item_idx] + sigma * rng.standard_normal(d.n)
        out.append(
            Truth(
                theta=theta,
                mu_theta=float("nan"),
                tau_theta=float("nan"),
                beta=beta,
                m=np.full(len(d.buckets), np.nan),
                tau_beta=float("nan"),
                sigma=sigma,
                zeta=v["zeta"][t],
                mu_zeta=float("nan"),
                rho=float("nan"),
                tau_zeta=float("nan"),
                cut=v["cut"][t],
                a=v["a"][t],
                lam=v["lam"][t],
                psi=v["psi"][t],
                q=q,
            )
        )
    return out


def simulate(template: ModelData, truth: Truth, rng: np.random.Generator) -> ModelData:
    """New ratings and scorer values from `truth`, with the same missing pattern as `template`."""
    rated = template.rated
    y = np.zeros(template.n, dtype=np.int64)
    latent = truth.q + truth.zeta[template.system_idx]
    y[rated] = draw_ratings(rng, latent[rated], truth.cut)

    k = template.obs_k
    xstar = truth.a[k] + truth.lam[k] * truth.q[template.obs_r]
    xstar += truth.psi[k] * rng.standard_normal(len(k))
    binary = template.binary[k]
    status = np.where(xstar <= 0.0, FLOOR, np.where(xstar >= 1.0, CEILING, INSIDE))
    status = np.where(binary, np.where(xstar > 0.0, CEILING, FLOOR), status)
    return ModelData(
        systems=template.systems,
        items=template.items,
        buckets=template.buckets,
        scorers=template.scorers,
        system_idx=template.system_idx,
        item_idx=template.item_idx,
        item_bucket=template.item_bucket,
        y=y,
        binary=template.binary,
        obs_r=template.obs_r,
        obs_k=template.obs_k,
        obs_x=np.where(status == INSIDE, xstar, np.nan),
        obs_status=status.astype(np.int64),
        focus=template.focus,
        family=template.family,
        log_size=template.log_size,
    )


def scores_matrix(data: ModelData) -> NDArray[np.float64]:
    """Back to an n x K scorer table. A pass on agreement or no_loop becomes NaN again."""
    out = np.full((data.n, len(data.scorers)), np.nan)
    value = np.where(
        data.obs_status == FLOOR, 0.0, np.where(data.obs_status == CEILING, 1.0, data.obs_x)
    )
    out[data.obs_r, data.obs_k] = value
    for name in ONE_SIDED:
        if name in data.scorers:
            j = data.scorers.index(name)
            out[out[:, j] == 1.0, j] = np.nan
    return out


def toy_design(
    rng: np.random.Generator,
    *,
    n_systems: int = 8,
    n_items: int = 20,
    n_buckets: int = 2,
    n_tobit: int = 2,
    n_probit: int = 2,
    rated_systems: int = 4,
    rated_items: int = 10,
    p_seen: float = 0.8,
) -> ModelData:
    """A small made-up design with placeholder values, for `simulate` to fill in.

    Systems come in pairs of one family at two sizes, and the families repeat every six
    systems. With 8 systems and 4 rated: systems 6 and 7 are unrated copies of the rated
    0 and 1 (same family and size), and 4 and 5 are a family with nothing rated."""
    sys_idx = np.repeat(np.arange(n_systems), n_items)
    item_idx = np.tile(np.arange(n_items), n_systems)
    n = len(sys_idx)
    names = tuple(f"tobit{j}" for j in range(n_tobit)) + BINARY[:n_probit]
    binary = np.array([j >= n_tobit for j in range(len(names))])
    seen = rng.random((n, len(names))) < p_seen
    seen[:, -1] = True  # like non_empty, one scorer is always there
    r, k = np.nonzero(seen)
    y = np.where((sys_idx < rated_systems) & (item_idx < rated_items), 1, 0).astype(np.int64)
    focus = np.arange(n_items) < rated_items
    return ModelData(
        systems=tuple(f"s{j}" for j in range(n_systems)),
        items=tuple(f"i{j}" for j in range(n_items)),
        buckets=tuple(f"b{j}" for j in range(n_buckets)),
        scorers=names,
        system_idx=sys_idx.astype(np.int64),
        item_idx=item_idx.astype(np.int64),
        item_bucket=(np.arange(n_items) % n_buckets).astype(np.int64),
        y=y,
        binary=binary,
        obs_r=r.astype(np.int64),
        obs_k=k.astype(np.int64),
        obs_x=np.full(len(r), np.nan),
        obs_status=np.zeros(len(r), dtype=np.int64),
        focus=focus,
        family=((np.arange(n_systems) // 2) % 3).astype(np.int64),
        log_size=0.8 * (np.arange(n_systems) % 2).astype(np.float64),
    )
