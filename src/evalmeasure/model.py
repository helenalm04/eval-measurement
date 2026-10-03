"""A latent quality model linking the harness scorers to my ratings, with a Gibbs sampler.

The model, every update and why each one is there are in docs/model.md."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import log_ndtr, ndtr

from evalmeasure.data import Responses, rating_to_100
from evalmeasure.mcmc import log_diff_ndtr, truncnorm

# Pass/fail scorers get a probit instead of a Tobit. Anything under 1 counts as a fail.
# no_loop is here because its only other values are 0.2 and 0.6 (a count of repeats).
BINARY = ("language", "complete", "contains_answer", "non_empty", "no_loop")

# These two only report when they find a problem and abstain otherwise, so a missing
# value mostly means "passed". Treating it as missing at random would throw away
# every pass and keep only the failures.
ONE_SIDED = ("agreement", "no_loop")

FLOOR, CEILING, INSIDE = 0, 1, 2
N_CATEGORIES = 5

# "none": my rating sees only q. "linked": it also sees a per-system content term zeta.
Content = Literal["none", "linked"]


@dataclass(frozen=True)
class ModelData:
    """What the sampler needs. Scorer values are a flat list of the observed (r, k) pairs."""

    systems: tuple[str, ...]
    items: tuple[str, ...]
    buckets: tuple[str, ...]
    scorers: tuple[str, ...]
    system_idx: NDArray[np.int64]
    item_idx: NDArray[np.int64]
    item_bucket: NDArray[np.int64]
    y: NDArray[np.int64]  # 1-5, or 0 if I didn't rate it (or it's hidden)
    binary: NDArray[np.bool_]  # per scorer
    obs_r: NDArray[np.int64]
    obs_k: NDArray[np.int64]
    obs_x: NDArray[np.float64]  # the value, only used when status is INSIDE
    obs_status: NDArray[np.int64]
    focus: NDArray[np.bool_]  # per item: the 50 items I rated, used for summaries

    @property
    def n(self) -> int:
        return len(self.system_idx)

    @property
    def rated(self) -> NDArray[np.bool_]:
        out: NDArray[np.bool_] = self.y > 0
        return out

    @property
    def lower(self) -> NDArray[np.float64]:
        """Where each scorer's x* gets censored from below: 0 for all of them."""
        return np.zeros(len(self.scorers))

    @property
    def upper(self) -> NDArray[np.float64]:
        """Censoring point from above: 1 for a Tobit scorer, 0 for a probit one."""
        return np.where(self.binary, 0.0, 1.0)


def prepare(
    data: Responses,
    *,
    hide: tuple[str, ...] = (),
    fill_one_sided: bool = True,
) -> ModelData:
    """Turn the response table into ModelData. `hide` drops my ratings of those systems."""
    scores = data.scores.copy()
    names = list(data.scorers)
    non_empty = scores[:, names.index("non_empty")] >= 1.0
    if fill_one_sided:
        agree = names.index("agreement")
        # an item where agreement ever fired expects Catalan and long enough answers
        fired = np.zeros(len(data.items), dtype=bool)
        fired[data.item_idx[~np.isnan(scores[:, agree])]] = True
        fill = np.isnan(scores[:, agree]) & fired[data.item_idx] & non_empty
        scores[fill, agree] = 1.0
        loop = names.index("no_loop")
        # no_loop also abstains on JSON items, where repetition is expected
        fill = np.isnan(scores[:, loop]) & (data.bucket != "structured_output") & non_empty
        scores[fill, loop] = 1.0

    binary = np.array([s in BINARY for s in names])
    r, k = np.nonzero(~np.isnan(scores))
    x = scores[r, k]
    status = np.where(x <= 0.0, FLOOR, np.where(x >= 1.0, CEILING, INSIDE))
    status = np.where(binary[k] & (status == INSIDE), FLOOR, status)

    y = np.where(data.rated, np.nan_to_num(data.human), 0.0).astype(np.int64)
    for name in hide:
        y[data.system_mask(name)] = 0

    buckets = tuple(sorted(set(data.bucket.tolist())))
    bucket_of = data.item_bucket()
    focus = np.zeros(len(data.items), dtype=bool)
    focus[data.item_idx[data.rated]] = True

    return ModelData(
        systems=data.systems,
        items=data.items,
        buckets=buckets,
        scorers=data.scorers,
        system_idx=data.system_idx,
        item_idx=data.item_idx,
        item_bucket=np.array([buckets.index(bucket_of[i]) for i in data.items], dtype=np.int64),
        y=y,
        binary=binary,
        obs_r=r.astype(np.int64),
        obs_k=k.astype(np.int64),
        obs_x=np.where(status == INSIDE, x, np.nan),
        obs_status=status.astype(np.int64),
        focus=focus,
    )


@dataclass(frozen=True)
class Priors:
    """Prior settings. Inverse-gamma priors on variances are (shape, rate)."""

    mu_theta_mean: float = 0.0
    mu_theta_sd: float = 2.0
    bucket_sd: float = 1.0
    tau_theta: tuple[float, float] = (2.0, 1.0)
    tau_beta: tuple[float, float] = (2.0, 0.5)
    sigma: tuple[float, float] = (2.0, 0.5)
    tau_zeta: tuple[float, float] = (2.0, 0.5)
    mu_zeta_sd: float = 1.0
    rho_sd: float = 1.0
    log_gap_sd: float = 1.0  # log(gamma_{j+1} - gamma_j) ~ N(0, log_gap_sd^2)
    a_sd: float = 2.0
    lam_sd: float = 1.0  # lambda ~ N(0, lam_sd^2) cut to lambda > 0
    psi: tuple[float, float] = (2.0, 0.1)


@dataclass
class State:
    theta: NDArray[np.float64]
    mu_theta: float
    tau2_theta: float
    beta: NDArray[np.float64]
    m: NDArray[np.float64]
    tau2_beta: float
    sigma2: float
    zeta: NDArray[np.float64]  # only the rated systems' entries are used
    tau2_zeta: float
    mu_zeta: float
    rho: float
    log_gap: NDArray[np.float64]  # 3 log gaps; gamma_1 = 0 is fixed
    a: NDArray[np.float64]
    lam: NDArray[np.float64]
    psi2: NDArray[np.float64]
    q: NDArray[np.float64]
    ystar: NDArray[np.float64]
    xstar: NDArray[np.float64]
    scorer_step: NDArray[np.float64]  # proposal scale per scorer
    scorer_cov: NDArray[np.float64]  # proposal shape per scorer, learnt in warm-up
    cut_step: float = 0.3  # proposal sds, tuned during warm-up only
    scale_step: float = 0.05
    sigma_step: float = 0.1
    accepted: int = 0
    proposed: int = 0

    @property
    def cut(self) -> NDArray[np.float64]:
        return cutpoints(self.log_gap)


def cutpoints(log_gap: NDArray[np.float64]) -> NDArray[np.float64]:
    """gamma_1..gamma_4 from the log gaps, with gamma_1 = 0. Works on (..., 3) arrays."""
    gaps = np.exp(log_gap)
    zero = np.zeros(gaps.shape[:-1] + (1,))
    out: NDArray[np.float64] = np.concatenate([zero, np.cumsum(gaps, axis=-1)], axis=-1)
    return out


def expected_rating(q: NDArray[np.float64], cut: NDArray[np.float64]) -> NDArray[np.float64]:
    """E[my rating on the 0-100 scale | q], which is 25 * sum_j Phi(q - gamma_j)."""
    p = ndtr(q[..., None] - cut[..., None, :])
    out: NDArray[np.float64] = 25.0 * p.sum(axis=-1)
    return out


def draw_ratings(
    rng: np.random.Generator, q: NDArray[np.float64], cut: NDArray[np.float64]
) -> NDArray[np.int64]:
    """Simulate 1-5 ratings: y = 1 + number of cutpoints below q + eta."""
    ystar = q + rng.standard_normal(q.shape)
    out: NDArray[np.int64] = 1 + (ystar[..., None] > cut[..., None, :]).sum(axis=-1)
    return out


def _inv_gamma(rng: np.random.Generator, shape: float, rate: float) -> float:
    return float(rate / rng.gamma(shape))


def rating_loglik(
    log_gap: NDArray[np.float64], mean: NDArray[np.float64], y: NDArray[np.int64]
) -> float:
    """log p(y | mean, gamma) with y* integrated out: sum of log P(y = k | mean)."""
    edges = np.concatenate([[-np.inf], cutpoints(log_gap), [np.inf]])
    return float(np.sum(log_diff_ndtr(edges[y - 1] - mean, edges[y] - mean)))


class Sampler:
    """One chain. `sweep` runs every update once."""

    def __init__(
        self,
        data: ModelData,
        priors: Priors,
        rng: np.random.Generator,
        state: State,
        content: Content = "linked",
    ) -> None:
        self.d = data
        self.p = priors
        self.rng = rng
        self.s = state
        self.content = content
        self.rated = data.rated
        self.rated_f = data.rated.astype(np.float64)
        self.rated_idx = np.flatnonzero(data.rated)
        self.y_rated = data.y[data.rated]
        self.sys_rated = data.system_idx[data.rated]
        self.inside = data.obs_status == INSIDE
        self.censored = ~self.inside
        lo, hi = data.lower[data.obs_k], data.upper[data.obs_k]
        floor = data.obs_status == FLOOR
        self.cens_lo = np.where(floor, -np.inf, hi)[self.censored]
        self.cens_hi = np.where(floor, lo, np.inf)[self.censored]
        self.history: list[NDArray[np.float64]] = []
        self.n_sys = len(data.systems)
        self.n_items = len(data.items)
        self.n_buckets = len(data.buckets)
        self.n_scorers = len(data.scorers)
        self.n_per_scorer = np.bincount(data.obs_k, minlength=self.n_scorers).astype(np.float64)
        self.items_per_bucket = np.bincount(data.item_bucket, minlength=self.n_buckets)
        self.rated_per_sys = np.bincount(self.sys_rated, minlength=self.n_sys)
        self.has_ratings = self.rated_per_sys > 0

    @classmethod
    def start(
        cls,
        data: ModelData,
        priors: Priors,
        rng: np.random.Generator,
        content: Content = "linked",
    ) -> Sampler:
        """A spread-out starting point, so that R-hat has something to detect."""
        n_sys, n_items, k = len(data.systems), len(data.items), len(data.scorers)
        theta = rng.normal(1.0, 1.5, n_sys)
        beta = rng.normal(0.0, 0.5, n_items)
        q = theta[data.system_idx] + beta[data.item_idx] + rng.normal(0.0, 0.5, data.n)
        state = State(
            theta=theta,
            mu_theta=float(theta.mean()),
            tau2_theta=1.0,
            beta=beta,
            m=np.zeros(len(data.buckets)),
            tau2_beta=0.25,
            sigma2=0.25,
            zeta=rng.normal(0.0, 0.5, n_sys) if content != "none" else np.zeros(n_sys),
            tau2_zeta=0.25,
            mu_zeta=0.0,
            rho=0.0,
            log_gap=rng.normal(0.0, 0.3, N_CATEGORIES - 2),
            a=np.where(data.binary, 0.0, 0.5) + rng.normal(0.0, 0.1, k),
            lam=np.where(data.binary, 1.0, 0.3) * rng.uniform(0.5, 1.5, k),
            psi2=np.where(data.binary, 1.0, 0.1),
            q=q,
            ystar=np.full(data.n, np.nan),
            xstar=np.where(data.obs_status == INSIDE, data.obs_x, 0.0),
            scorer_step=np.full(k, 0.5),
            scorer_cov=np.tile(0.01 * np.eye(3), (k, 1, 1)),
        )
        sampler = cls(data, priors, rng, state, content)
        sampler.update_xstar()
        sampler.update_ystar()
        return sampler

    def rating_mean(self) -> NDArray[np.float64]:
        """q_r + zeta_s for the rated responses: what my rating is a noisy reading of."""
        s = self.s
        out: NDArray[np.float64] = s.q[self.rated_idx] + s.zeta[self.sys_rated]
        return out

    def update_xstar(self) -> None:
        """Censored scorer values: x* ~ N(a + lam q, psi^2) cut to where it must be."""
        s, d = self.s, self.d
        k = d.obs_k[self.censored]
        mean = s.a[k] + s.lam[k] * s.q[d.obs_r[self.censored]]
        s.xstar[self.censored] = truncnorm(
            self.rng, mean, np.sqrt(s.psi2[k]), self.cens_lo, self.cens_hi
        )

    def update_cutpoints(self, adapt: bool, n_steps: int = 2) -> None:
        """Random-walk Metropolis on the log gaps, with y* integrated out."""
        s, p = self.s, self.p
        if len(self.rated_idx) == 0:
            s.log_gap = self.rng.normal(0.0, p.log_gap_sd, N_CATEGORIES - 2)
            return
        mean = self.rating_mean()

        def log_post(g: NDArray[np.float64]) -> float:
            prior = -0.5 * float(np.sum(g**2)) / p.log_gap_sd**2
            return rating_loglik(g, mean, self.y_rated) + prior

        current = log_post(s.log_gap)
        for _ in range(n_steps):
            proposal = s.log_gap + s.cut_step * self.rng.standard_normal(N_CATEGORIES - 2)
            new = log_post(proposal)
            accept_prob = float(np.exp(min(0.0, new - current)))
            s.proposed += 1
            if self.rng.random() < accept_prob:
                s.log_gap, current = proposal, new
                s.accepted += 1
            if adapt:
                # aim for roughly 30% acceptance
                s.cut_step *= float(np.exp(0.05 * (accept_prob - 0.3)))

    def update_ystar(self) -> None:
        """Latent ratings: y* ~ N(q + zeta, 1) cut to (gamma_{y-1}, gamma_y]."""
        s = self.s
        edges = np.concatenate([[-np.inf], s.cut, [np.inf]])
        y = self.y_rated
        s.ystar[self.rated_idx] = truncnorm(
            self.rng, self.rating_mean(), 1.0, edges[y - 1], edges[y]
        )

    def measurements(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """What y* and x* say about each q_r: a precision P_r and a sum D_r (docs/model.md)."""
        s, d = self.s, self.d
        k = d.obs_k
        inv = 1.0 / s.psi2
        precision = self.rated_f + np.bincount(d.obs_r, (s.lam**2 * inv)[k], minlength=d.n)
        human = np.zeros(d.n)
        human[self.rated_idx] = s.ystar[self.rated_idx] - s.zeta[self.sys_rated]
        total = human + np.bincount(d.obs_r, (s.lam * inv)[k] * (s.xstar - s.a[k]), minlength=d.n)
        return precision, total

    def theta_conditional(
        self, precision: NDArray[np.float64], total: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Precision and (precision x mean) of each theta_s, with q integrated out."""
        s, d = self.s, self.d
        # without q, D_r / P_r ~ N(theta + beta, sigma^2 + 1 / P_r)
        w = precision / (1.0 + s.sigma2 * precision)
        wq = total / (1.0 + s.sigma2 * precision)
        prec = 1.0 / s.tau2_theta + np.bincount(d.system_idx, w, minlength=self.n_sys)
        num = s.mu_theta / s.tau2_theta + np.bincount(
            d.system_idx, wq - w * s.beta[d.item_idx], minlength=self.n_sys
        )
        # a rated system's zeta_s ~ N(mu_zeta + rho theta_s, tau_zeta^2) involves theta_s too
        has = self.has_ratings
        prec = prec + np.where(has, s.rho**2 / s.tau2_zeta, 0.0)
        num = num + np.where(has, s.rho * (s.zeta - s.mu_zeta) / s.tau2_zeta, 0.0)
        return prec.astype(np.float64), num.astype(np.float64)

    def sigma_log_target(
        self, h: float, precision: NDArray[np.float64], total: NDArray[np.float64]
    ) -> float:
        """log p(log sigma^2 = h | everything but q), with q integrated out."""
        s, d, p = self.s, self.d, self.p
        var = np.exp(h) + 1.0 / precision
        resid = total / precision - s.theta[d.system_idx] - s.beta[d.item_idx]
        lik = -0.5 * float(np.sum(np.log(var) + resid**2 / var))
        shape, rate = p.sigma
        # inverse-gamma prior on sigma^2, plus the Jacobian of sigma^2 -> h
        return float(lik - (shape + 1.0) * h - rate * np.exp(-h) + h)

    def update_sigma(
        self,
        precision: NDArray[np.float64],
        total: NDArray[np.float64],
        adapt: bool,
        n_steps: int = 2,
    ) -> None:
        """Random-walk Metropolis on log sigma^2 with q integrated out."""
        s, rng = self.s, self.rng
        h = float(np.log(s.sigma2))
        current = self.sigma_log_target(h, precision, total)
        for _ in range(n_steps):
            prop = h + s.sigma_step * rng.standard_normal()
            new = self.sigma_log_target(prop, precision, total)
            accept_prob = float(np.exp(min(0.0, new - current)))
            if rng.random() < accept_prob:
                h, current = prop, new
            if adapt:
                s.sigma_step *= float(np.exp(0.05 * (accept_prob - 0.3)))
        s.sigma2 = float(np.exp(h))

    def update_structure(self, precision: NDArray[np.float64], total: NDArray[np.float64]) -> None:
        """theta, beta, the bucket means and mu_theta, all with q integrated out."""
        s, d, p, rng = self.s, self.d, self.p, self.rng
        w = precision / (1.0 + s.sigma2 * precision)
        wq = total / (1.0 + s.sigma2 * precision)
        sys, item = d.system_idx, d.item_idx

        prec, num = self.theta_conditional(precision, total)
        s.theta = num / prec + rng.standard_normal(self.n_sys) / np.sqrt(prec)

        prec = 1.0 / s.tau2_beta + np.bincount(item, w, minlength=self.n_items).astype(np.float64)
        num = s.m[d.item_bucket] / s.tau2_beta + np.bincount(
            item, wq - w * s.theta[sys], minlength=self.n_items
        )
        s.beta = num / prec + rng.standard_normal(self.n_items) / np.sqrt(prec)

        prec_mu = 1.0 / p.mu_theta_sd**2 + self.n_sys / s.tau2_theta
        num_mu = p.mu_theta_mean / p.mu_theta_sd**2 + s.theta.sum() / s.tau2_theta
        s.mu_theta = float(num_mu / prec_mu + rng.standard_normal() / np.sqrt(prec_mu))

        prec_m = 1.0 / p.bucket_sd**2 + self.items_per_bucket / s.tau2_beta
        num_m = np.bincount(d.item_bucket, s.beta, minlength=self.n_buckets) / s.tau2_beta
        s.m = num_m / prec_m + rng.standard_normal(self.n_buckets) / np.sqrt(prec_m)

        # Shift every system up by c and every item down by c (and mu_zeta down by
        # rho c, so zeta's link to theta doesn't change). Nothing in the data notices,
        # only the priors on mu_theta, the bucket means and mu_zeta.
        prec_c = (
            1.0 / p.mu_theta_sd**2 + self.n_buckets / p.bucket_sd**2 + s.rho**2 / p.mu_zeta_sd**2
        )
        num_c = (
            (p.mu_theta_mean - s.mu_theta) / p.mu_theta_sd**2
            + s.m.sum() / p.bucket_sd**2
            + s.rho * s.mu_zeta / p.mu_zeta_sd**2
        )
        c = num_c / prec_c + rng.standard_normal() / np.sqrt(prec_c)
        s.theta += c
        s.mu_theta += c
        s.beta -= c
        s.m -= c
        s.mu_zeta -= s.rho * c

    def update_q(self, precision: NDArray[np.float64], total: NDArray[np.float64]) -> None:
        """q_r: its N(theta + beta, sigma^2) prior times the measurement likelihood."""
        s, d = self.s, self.d
        prior_mean = s.theta[d.system_idx] + s.beta[d.item_idx]
        prec = 1.0 / s.sigma2 + precision
        mean = (prior_mean / s.sigma2 + total) / prec
        s.q = mean + self.rng.standard_normal(d.n) / np.sqrt(prec)

    def update_content(self) -> None:
        """zeta_s for the systems I rated, then mu_zeta, rho and tau_zeta.

        Unrated systems' zeta only gets drawn when recording, in `content_all`."""
        if self.content == "none":
            return
        s, p, rng = self.s, self.p, self.rng
        has = self.has_ratings
        link = s.mu_zeta + s.rho * s.theta
        resid = s.ystar[self.rated_idx] - s.q[self.rated_idx]
        prec = 1.0 / s.tau2_zeta + self.rated_per_sys
        num = link / s.tau2_zeta + np.bincount(self.sys_rated, resid, minlength=self.n_sys)
        draw = num / prec + rng.standard_normal(self.n_sys) / np.sqrt(prec)
        s.zeta = np.where(has, draw, 0.0)

        z, th = s.zeta[has], s.theta[has]
        # Bayesian linear regression of zeta on (1, theta) over the rated systems
        h11 = 1.0 / p.mu_zeta_sd**2 + len(z) / s.tau2_zeta
        h12 = float(th.sum()) / s.tau2_zeta
        h22 = 1.0 / p.rho_sd**2 + float(th @ th) / s.tau2_zeta
        r1 = float(z.sum()) / s.tau2_zeta
        r2 = float(th @ z) / s.tau2_zeta
        cov = np.linalg.inv(np.array([[h11, h12], [h12, h22]]))
        mean = cov @ np.array([r1, r2])
        s.mu_zeta, s.rho = (float(v) for v in rng.multivariate_normal(mean, cov))
        dev = z - s.mu_zeta - s.rho * th
        shape, rate = p.tau_zeta
        s.tau2_zeta = _inv_gamma(rng, shape + len(z) / 2, rate + 0.5 * float(dev @ dev))

    def content_all(self) -> NDArray[np.float64]:
        """zeta for every system: the sampled value if I rated it, a fresh draw if not."""
        s = self.s
        if self.content == "none":
            return np.zeros(self.n_sys)
        new = (
            s.mu_zeta
            + s.rho * s.theta
            + np.sqrt(s.tau2_zeta) * self.rng.standard_normal(self.n_sys)
        )
        out: NDArray[np.float64] = np.where(self.has_ratings, s.zeta, new)
        return out

    def update_variances(self) -> None:
        s, d, p, rng = self.s, self.d, self.p, self.rng
        resid = s.q - s.theta[d.system_idx] - s.beta[d.item_idx]
        s.sigma2 = _inv_gamma(rng, p.sigma[0] + d.n / 2, p.sigma[1] + 0.5 * float(resid @ resid))
        dev = s.theta - s.mu_theta
        s.tau2_theta = _inv_gamma(
            rng, p.tau_theta[0] + self.n_sys / 2, p.tau_theta[1] + 0.5 * float(dev @ dev)
        )
        dev = s.beta - s.m[d.item_bucket]
        s.tau2_beta = _inv_gamma(
            rng, p.tau_beta[0] + self.n_items / 2, p.tau_beta[1] + 0.5 * float(dev @ dev)
        )

    def update_scorers(self) -> None:
        """(a_k, lam_k) by Bayesian linear regression of x* on q, then psi_k^2."""
        s, d, p, rng = self.s, self.d, self.p, self.rng
        k, kk = d.obs_k, self.n_scorers
        q = s.q[d.obs_r]
        x = s.xstar
        n = self.n_per_scorer
        sq = np.bincount(k, q, minlength=kk)
        sqq = np.bincount(k, q * q, minlength=kk)
        sx = np.bincount(k, x, minlength=kk)
        sqx = np.bincount(k, q * x, minlength=kk)

        inv = 1.0 / s.psi2
        # posterior precision [[h11, h12], [h12, h22]] and right-hand side (r1, r2)
        h11 = 1.0 / p.a_sd**2 + n * inv
        h12 = sq * inv
        h22 = 1.0 / p.lam_sd**2 + sqq * inv
        r1 = sx * inv
        r2 = sqx * inv
        det = h11 * h22 - h12**2
        v11, v12, v22 = h22 / det, -h12 / det, h11 / det
        mean_a = v11 * r1 + v12 * r2
        mean_lam = v12 * r1 + v22 * r2

        # bivariate normal cut to lam > 0: lam from its marginal, then a given lam
        s.lam = truncnorm(rng, mean_lam, np.sqrt(v22), 0.0, np.inf)
        cond_mean = mean_a + v12 / v22 * (s.lam - mean_lam)
        cond_var = v11 - v12**2 / v22
        s.a = cond_mean + rng.standard_normal(kk) * np.sqrt(cond_var)

        resid = x - s.a[k] - s.lam[k] * q
        ssr = np.bincount(k, resid**2, minlength=kk).astype(np.float64)
        new = (p.psi[1] + ssr / 2) / rng.gamma(p.psi[0] + n / 2)
        # a probit scorer has its scale fixed at 1, otherwise it isn't identified
        s.psi2 = np.where(d.binary, 1.0, new)

        self.rescale_probits(ssr)

    def probit_scale_conditional(
        self, ssr: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Gamma shape and rate of g^2 in `rescale_probits`, for every scorer."""
        s, p = self.s, self.p
        rate = 0.5 * ssr + 0.5 * s.a**2 / p.a_sd**2 + 0.5 * s.lam**2 / p.lam_sd**2
        return self.n_per_scorer / 2 + 1.0, rate

    def rescale_probits(self, ssr: NDArray[np.float64]) -> None:
        """Multiply each probit scorer's x*, a_k and lam_k by a common g (Liu and Wu, 1999).

        A probit only sees the sign of x*, so only the priors decide g."""
        s, d, rng = self.s, self.d, self.rng
        shape, rate = self.probit_scale_conditional(ssr)
        g2 = rng.gamma(shape) / rate
        g = np.where(d.binary, np.sqrt(g2), 1.0)
        s.a *= g
        s.lam *= g
        s.xstar *= g[d.obs_k]

    def scorer_loglik(
        self, a: NDArray[np.float64], lam: NDArray[np.float64], psi: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """log p(scorer values | q) for each scorer, with the censored x* integrated out."""
        d = self.d
        k = d.obs_k
        mu = a[k] + lam[k] * self.s.q[d.obs_r]
        sd = psi[k]
        z_in = (d.obs_x - mu) / sd
        per = np.where(
            self.inside,
            -0.5 * np.nan_to_num(z_in) ** 2 - np.log(sd),
            np.where(
                d.obs_status == FLOOR,
                log_ndtr((d.lower[k] - mu) / sd),
                log_ndtr((mu - d.upper[k]) / sd),
            ),
        )
        out: NDArray[np.float64] = np.bincount(k, per, minlength=self.n_scorers).astype(np.float64)
        return out

    def scorer_log_target(
        self, u: NDArray[np.float64], qbar: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Log density of u = (a + lam qbar, log lam, log psi) per scorer, x* integrated out."""
        p = self.p
        lam, psi = np.exp(u[:, 1]), np.exp(u[:, 2])
        a = u[:, 0] - lam * qbar
        prior = -0.5 * a**2 / p.a_sd**2 - 0.5 * lam**2 / p.lam_sd**2
        # psi is fixed at 1 for a probit scorer, so it has no prior there
        prior += np.where(
            self.d.binary, 0.0, -(p.psi[0] + 1.0) * np.log(psi**2) - p.psi[1] / psi**2
        )
        # Jacobian of (a, lam, psi^2) -> u is lam * 2 psi^2
        out: NDArray[np.float64] = self.scorer_loglik(a, lam, psi) + prior + u[:, 1] + 2 * u[:, 2]
        return out

    def update_scorers_collapsed(self, adapt: bool, n_steps: int = 2) -> None:
        """Random-walk Metropolis on each scorer's (a, lam, psi), with x* integrated out.

        Needed because the Gibbs update given x* crawls when most values are censored."""
        s, d, rng = self.s, self.d, self.rng
        qbar = np.bincount(d.obs_k, s.q[d.obs_r], minlength=self.n_scorers) / np.maximum(
            self.n_per_scorer, 1.0
        )
        u = np.column_stack([s.a + s.lam * qbar, np.log(s.lam), 0.5 * np.log(s.psi2)])
        current = self.scorer_log_target(u, qbar)
        chol = np.linalg.cholesky(s.scorer_cov)
        for _ in range(n_steps):
            z = rng.standard_normal((self.n_scorers, 3))
            prop = u + s.scorer_step[:, None] * np.einsum("kij,kj->ki", chol, z)
            prop[:, 2] = np.where(d.binary, 0.0, prop[:, 2])
            new = self.scorer_log_target(prop, qbar)
            log_ratio = new - current
            accept = np.log(rng.random(self.n_scorers)) < log_ratio
            u = np.where(accept[:, None], prop, u)
            current = np.where(accept, new, current)
            if adapt:
                prob = np.exp(np.minimum(log_ratio, 0.0))
                s.scorer_step = s.scorer_step * np.exp(0.05 * (prob - 0.3))
        s.lam = np.exp(u[:, 1])
        s.a = u[:, 0] - s.lam * qbar
        s.psi2 = np.exp(2 * u[:, 2])
        if adapt:
            # learn each scorer's proposal shape from the second half of warm-up so far
            self.history.append(u.copy())
            if len(self.history) >= 100 and len(self.history) % 50 == 0:
                recent = np.array(self.history[len(self.history) // 2 :])
                cov = np.einsum("tki,tkj->kij", recent - recent.mean(0), recent - recent.mean(0))
                cov /= len(recent) - 1
                s.scorer_cov = cov + 1e-6 * np.eye(3)

    def location_conditional(self) -> tuple[float, float]:
        """Precision and (precision x mean) of c in `shift_location`."""
        s, p = self.s, self.p
        e = s.ystar[self.rated_idx] - self.rating_mean()
        prec = (
            len(e)
            + 1.0 / p.mu_theta_sd**2
            + float(np.sum(s.lam**2)) / p.a_sd**2
            + s.rho**2 / p.mu_zeta_sd**2
        )
        num = (
            float(e.sum())
            - (s.mu_theta - p.mu_theta_mean) / p.mu_theta_sd**2
            + float(np.sum(s.lam * s.a)) / p.a_sd**2
            + s.rho * s.mu_zeta / p.mu_zeta_sd**2
        )
        return prec, num

    def apply_location(self, c: float) -> None:
        s = self.s
        s.q += c
        s.theta += c
        s.mu_theta += c
        s.a -= s.lam * c
        s.mu_zeta -= s.rho * c

    def shift_location(self) -> None:
        """Move q up by c and each a_k down by lam_k c. The scorers can't tell, so c is cheap."""
        prec, num = self.location_conditional()
        self.apply_location(num / prec + self.rng.standard_normal() / np.sqrt(prec))

    def content_conditional(self) -> tuple[float, float]:
        """Precision and (precision x mean) of c in `shift_content`."""
        s, p = self.s, self.p
        prec = 1.0 / p.mu_theta_sd**2 + float(np.sum(s.lam**2)) / p.a_sd**2
        num = (
            -(s.mu_theta - p.mu_theta_mean) / p.mu_theta_sd**2
            + float(np.sum(s.lam * s.a)) / p.a_sd**2
        )
        prec += (1.0 + s.rho) ** 2 / p.mu_zeta_sd**2
        num += (1.0 + s.rho) * s.mu_zeta / p.mu_zeta_sd**2
        return prec, num

    def apply_content(self, c: float) -> None:
        s = self.s
        s.q += c
        s.theta += c
        s.mu_theta += c
        s.a -= s.lam * c
        s.zeta = np.where(self.has_ratings, s.zeta - c, 0.0)
        # so each zeta keeps its distance from the line mu_zeta + rho theta
        s.mu_zeta -= (1.0 + s.rho) * c

    def shift_content(self) -> None:
        """Move q up by c and the rated systems' zeta down by c. My ratings can't tell."""
        if self.content == "none":
            return
        prec, num = self.content_conditional()
        self.apply_content(num / prec + self.rng.standard_normal() / np.sqrt(prec))

    def apply_stretch(self, g: float) -> None:
        s = self.s
        s.q *= g
        s.theta *= g
        s.mu_theta *= g
        s.beta *= g
        s.m *= g
        s.sigma2 *= g**2
        s.tau2_theta *= g**2
        s.tau2_beta *= g**2
        s.lam /= g
        s.rho /= g

    def scale_log_density(self, h: float) -> float:
        """Log density of the stretch g = e^h, up to a constant."""
        s, p = self.s, self.p
        r = self.rated_idx
        g = np.exp(h)
        q, e = s.q[r], s.ystar[r] - s.zeta[self.sys_rated]
        out = -0.5 * (g**2 * float(q @ q) - 2.0 * g * float(e @ q))
        out -= 0.5 * (g * s.mu_theta - p.mu_theta_mean) ** 2 / p.mu_theta_sd**2
        out -= 0.5 * g**2 * float(s.m @ s.m) / p.bucket_sd**2
        for (shape, rate), var in (
            (p.sigma, s.sigma2),
            (p.tau_theta, s.tau2_theta),
            (p.tau_beta, s.tau2_beta),
        ):
            out += -2.0 * shape * h - rate / (g**2 * var)
        out -= 0.5 * float(s.lam @ s.lam) / (g**2 * p.lam_sd**2)
        out += (1 + self.n_buckets - self.n_scorers) * h
        if self.content == "linked":
            # rho is divided by g too, so that rho theta stays the same
            out -= 0.5 * (s.rho / g) ** 2 / p.rho_sd**2 + h
        return float(out)

    def stretch(self, adapt: bool, n_steps: int = 3) -> None:
        """Multiply q and everything on its scale by g, and divide each lam_k by g.

        The scorers can't see this, and most responses have no rating to fix the scale."""
        s, rng = self.s, self.rng
        for _ in range(n_steps):
            h = s.scale_step * rng.standard_normal()
            log_ratio = self.scale_log_density(h) - self.scale_log_density(0.0)
            accept_prob = float(np.exp(min(0.0, log_ratio)))
            if rng.random() < accept_prob:
                self.apply_stretch(float(np.exp(h)))
            if adapt:
                s.scale_step *= float(np.exp(0.05 * (accept_prob - 0.3)))

    def sweep(self, adapt: bool = False) -> None:
        self.update_scorers_collapsed(adapt)
        self.update_xstar()
        self.update_cutpoints(adapt)
        self.update_ystar()
        precision, total = self.measurements()
        self.update_sigma(precision, total, adapt)
        self.update_structure(precision, total)
        self.update_q(precision, total)
        self.update_content()
        self.shift_location()
        self.shift_content()
        self.stretch(adapt)
        self.update_variances()
        self.update_scorers()


@dataclass
class Posterior:
    """Draws from all chains, each (chains, draws, ...). q is only kept every `q_every` draws."""

    data: ModelData
    priors: Priors
    content: Content
    draws: dict[str, NDArray[np.float64]]
    q: NDArray[np.float64]
    q_every: int
    accept_rate: NDArray[np.float64]
    seconds: float

    def flat(self, name: str) -> NDArray[np.float64]:
        x = self.draws[name]
        out: NDArray[np.float64] = x.reshape((-1,) + x.shape[2:])
        return out

    def thinned(self, name: str) -> NDArray[np.float64]:
        """The draws of `name` that line up with the kept q draws, chains flattened."""
        x = self.draws[name][:, :: self.q_every]
        out: NDArray[np.float64] = x.reshape((-1,) + x.shape[2:])
        return out

    def q_flat(self) -> NDArray[np.float64]:
        out: NDArray[np.float64] = self.q.reshape(-1, self.q.shape[-1])
        return out

    def response_scores(self) -> NDArray[np.float64]:
        """E[my rating, 0-100] for every response and every kept draw: (draws, n)."""
        zeta = self.thinned("zeta")[:, self.data.system_idx]
        return expected_rating(self.q_flat() + zeta, self.thinned("cut"))


def system_means(
    values: NDArray[np.float64], system_idx: NDArray[np.int64], n_sys: int
) -> NDArray[np.float64]:
    total = np.bincount(system_idx, values, minlength=n_sys)
    count = np.bincount(system_idx, minlength=n_sys)
    out: NDArray[np.float64] = total / np.maximum(count, 1)
    return out


def fit(
    data: ModelData,
    *,
    chains: int = 4,
    warmup: int = 1000,
    draws: int = 1000,
    seed: int = 0,
    priors: Priors | None = None,
    content: Content = "linked",
    q_every: int = 10,
) -> Posterior:
    """Run independent chains one after the other, all seeded from `seed`."""
    priors = priors or Priors()
    t0 = time.perf_counter()
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(chains)]
    n_sys = len(data.systems)
    focus_rows = data.focus[data.item_idx]
    focus_sys = data.system_idx[focus_rows]

    store: dict[str, list[list[NDArray[np.float64]]]] = {}
    q_store: list[list[NDArray[np.float64]]] = []
    accept = np.zeros(chains)

    for c, rng in enumerate(rngs):
        sampler = Sampler.start(data, priors, rng, content)
        for _ in range(warmup):
            sampler.sweep(adapt=True)
        sampler.s.accepted = sampler.s.proposed = 0
        rows: dict[str, list[NDArray[np.float64]]] = {}
        q_rows: list[NDArray[np.float64]] = []
        for t in range(draws):
            sampler.sweep()
            s = sampler.s
            cut = s.cut
            zeta = sampler.content_all()
            latent = s.q + zeta[data.system_idx]
            score = expected_rating(latent, cut)
            rep = rating_to_100(draw_ratings(rng, latent[focus_rows], cut).astype(np.float64))
            # score: expected 0-100 rating over all items. score50: over my 50 items.
            # rep50: the mean of 50 simulated ratings, so it includes my rating noise.
            row = {
                "theta": s.theta,
                "mu_theta": s.mu_theta,
                "tau_theta": np.sqrt(s.tau2_theta),
                "beta": s.beta,
                "m": s.m,
                "tau_beta": np.sqrt(s.tau2_beta),
                "sigma": np.sqrt(s.sigma2),
                "zeta": zeta,
                "tau_zeta": np.sqrt(s.tau2_zeta),
                "mu_zeta": s.mu_zeta,
                "rho": s.rho,
                "cut": cut,
                "a": s.a,
                "lam": s.lam,
                "psi": np.sqrt(s.psi2),
                "score": system_means(score, data.system_idx, n_sys),
                "score50": system_means(score[focus_rows], focus_sys, n_sys),
                "rep50": system_means(rep, focus_sys, n_sys),
            }
            for name, value in row.items():
                rows.setdefault(name, []).append(np.array(value, dtype=np.float64))
            if t % q_every == 0:
                q_rows.append(s.q.copy())
        accept[c] = sampler.s.accepted / max(sampler.s.proposed, 1)
        for name, values in rows.items():
            store.setdefault(name, []).append(values)
        q_store.append(q_rows)

    return Posterior(
        data=data,
        priors=priors,
        content=content,
        draws={name: np.array(v) for name, v in store.items()},
        q=np.array(q_store),
        q_every=q_every,
        accept_rate=accept,
        seconds=time.perf_counter() - t0,
    )


def scorer_information(
    q: NDArray[np.float64],
    a: float,
    lam: float,
    psi: float,
    lower: float,
    upper: float,
) -> NDArray[np.float64]:
    """Fisher information about q in one reading of a censored scorer (docs/model.md)."""
    mu = a + lam * q
    al = (lower - mu) / psi
    b = (upper - mu) / psi
    phi_a = np.exp(-0.5 * al**2) / np.sqrt(2 * np.pi)
    phi_b = np.exp(-0.5 * b**2) / np.sqrt(2 * np.pi)
    cdf_a = ndtr(al)
    sf_b = ndtr(-b)
    with np.errstate(divide="ignore", invalid="ignore"):
        low = np.where(cdf_a > 0, phi_a**2 / cdf_a, 0.0)
        high = np.where(sf_b > 0, phi_b**2 / sf_b, 0.0)
    middle = (ndtr(b) - cdf_a) - (b * phi_b - al * phi_a)
    out: NDArray[np.float64] = lam**2 * (low + high + middle) / psi**2
    return out


def rating_information(q: NDArray[np.float64], cut: NDArray[np.float64]) -> NDArray[np.float64]:
    """Fisher information about q in one of my ratings: sum_k P'(y = k)^2 / P(y = k)."""
    edges = np.concatenate([[-np.inf], cut, [np.inf]])
    total = np.zeros_like(q)
    for k in range(N_CATEGORIES):
        lo, hi = edges[k] - q, edges[k + 1] - q
        prob = ndtr(hi) - ndtr(lo)
        dprob = (np.exp(-0.5 * lo**2) - np.exp(-0.5 * hi**2)) / np.sqrt(2 * np.pi)
        with np.errstate(divide="ignore", invalid="ignore"):
            total += np.where(prob > 0, dprob**2 / prob, 0.0)
    return total
