import copy

import numpy as np
import pytest
from scipy import stats
from scipy.special import ndtr

from evalmeasure.data import load
from evalmeasure.mcmc import ess_bulk, log_diff_ndtr, rhat, split_rhat, truncnorm
from evalmeasure.model import (
    INSIDE,
    Priors,
    Sampler,
    correlation,
    expected_rating,
    fit,
    prepare,
    rating_information,
    scorer_information,
)
from evalmeasure.simulate import Truth, harness_score, scores_matrix, simulate, toy_design

# The truncated normal sampler


@pytest.mark.parametrize(
    ("lo", "hi"),
    [(-1.0, 1.0), (2.0, np.inf), (-np.inf, -3.0), (5.0, 5.5), (0.3, 0.31), (-np.inf, np.inf)],
)
def test_truncnorm_moments_match_scipy(lo, hi):
    rng = np.random.default_rng(0)
    n = 200_000
    x = truncnorm(rng, np.zeros(n), np.ones(n), lo, hi)
    assert np.all((x >= lo) & (x <= hi))
    mean, var = stats.truncnorm.stats(lo, hi, moments="mv")
    se = np.sqrt(var / n)
    assert abs(x.mean() - mean) < 5 * se + 1e-12
    assert abs(x.var() / var - 1) < 0.02


def test_truncnorm_far_in_the_tails():
    # inverse-CDF on the plain scale would return inf or nan here
    rng = np.random.default_rng(1)
    x = truncnorm(rng, np.zeros(10_000), 1.0, 30.0, np.inf)
    assert np.all(np.isfinite(x)) and np.all(x >= 30.0)
    # the mean of N(0,1) beyond 30 is about 30 + 1/30
    assert abs(x.mean() - 30.033) < 0.01
    y = truncnorm(rng, np.zeros(10_000), 1.0, -np.inf, -35.0)
    assert np.all(np.isfinite(y)) and np.all(y <= -35.0)


def test_truncnorm_with_a_mean_and_sd_per_draw():
    rng = np.random.default_rng(2)
    mean = np.array([0.0, 10.0, -4.0] * 50_000)
    sd = np.array([1.0, 2.0, 0.5] * 50_000)
    x = truncnorm(rng, mean, sd, mean, np.inf)  # each one cut at its own mean
    half_normal_mean = np.sqrt(2 / np.pi)
    for j in range(3):
        got = (x[j::3] - mean[j::3]).mean() / sd[j]
        assert abs(got - half_normal_mean) < 0.01


def test_log_diff_ndtr():
    a = np.array([-1.0, 0.5, 8.0, -40.0])
    b = np.array([1.0, 2.0, 9.0, -39.0])
    got = log_diff_ndtr(a, b)
    assert np.allclose(got[:2], np.log(ndtr(b[:2]) - ndtr(a[:2])))
    # in the tails compare with scipy's log survival function
    sf8, sf9 = stats.norm.logsf(8.0), stats.norm.logsf(9.0)
    assert np.isclose(got[2], sf8 + np.log1p(-np.exp(sf9 - sf8)), rtol=1e-8)
    assert np.isfinite(got[3])


# R-hat and ESS


def test_rhat_and_ess_on_iid_draws():
    x = np.random.default_rng(3).standard_normal((4, 1000))
    assert rhat(x) < 1.01
    assert split_rhat(x) < 1.01
    assert 3000 < ess_bulk(x) < 5000


def test_ess_on_ar1():
    rng = np.random.default_rng(4)
    phi = 0.9
    x = np.zeros((4, 5000))
    for t in range(1, 5000):
        x[:, t] = phi * x[:, t - 1] + rng.standard_normal(4)
    expected = x.size * (1 - phi) / (1 + phi)  # about 1,050
    assert 0.7 * expected < ess_bulk(x) < 1.3 * expected


def test_rhat_catches_chains_that_disagree():
    x = np.random.default_rng(5).standard_normal((4, 500))
    x[0] += 1.5
    assert rhat(x) > 1.1
    # a chain that drifts only shows up once the chains are split
    drift = np.random.default_rng(6).standard_normal((4, 500)) + np.linspace(0, 3, 500)
    assert split_rhat(drift) > 1.1


# Data preparation and the harness rule


def test_harness_rule_reproduces_the_table():
    d = load()
    got = harness_score(d.scores, d.scorers)
    assert np.allclose(got, d.harness, atol=1e-5)


def test_prepare_fills_one_sided_scorers_and_hides_ratings():
    d = load()
    md = prepare(d)
    k = d.scorers.index("no_loop")
    seen = (~np.isnan(d.scores[:, k])).sum()
    assert (md.obs_k == k).sum() > seen
    assert md.rated.sum() == 350
    hidden = prepare(d, hide=("gpt-oss-120b",))
    assert hidden.rated.sum() == 300
    # binary scorers never have a value in between
    assert not np.any(md.binary[md.obs_k] & (md.obs_status == INSIDE))


def test_scores_matrix_round_trip():
    d = load()
    md = prepare(d)
    back = scores_matrix(md)
    names = list(d.scorers)
    for j in [names.index("chrf"), names.index("lexicon"), names.index("agreement")]:
        assert np.allclose(back[:, j], d.scores[:, j], equal_nan=True)


# Each conditional update against a direct calculation


def _small_sampler(content="linked", seed=0):
    rng = np.random.default_rng(seed)
    # the gp model needs related systems on both sides: rated ones that share a family,
    # and unrated copies of rated ones (see toy_design)
    n_sys, n_rated = (8, 4) if content == "gp" else (4, 2)
    md = toy_design(rng, n_systems=n_sys, n_items=6, rated_systems=n_rated, rated_items=4)
    truth = _hand_truth(md, rng)
    md = simulate(md, truth, rng)
    smp = Sampler.start(md, Priors(), rng, content)
    for _ in range(20):
        smp.sweep()
    return smp


def _hand_truth(md, rng):
    n_sys, k = len(md.systems), len(md.scorers)
    theta = np.linspace(-0.5, 2.0, n_sys)
    beta = rng.normal(0.0, 0.3, len(md.items))
    q = theta[md.system_idx] + beta[md.item_idx] + 0.4 * rng.standard_normal(md.n)
    return Truth(
        theta=theta,
        mu_theta=0.75,
        tau_theta=1.0,
        beta=beta,
        m=np.zeros(len(md.buckets)),
        tau_beta=0.3,
        sigma=0.4,
        zeta=0.3 * theta - 0.5,
        mu_zeta=-0.5,
        rho=0.3,
        tau_zeta=0.2,
        cut=np.array([0.0, 0.7, 1.2, 2.0]),
        a=np.where(md.binary, -0.5, 0.2)[:k],
        lam=np.where(md.binary, 1.0, 0.3)[:k],
        psi=np.where(md.binary, 1.0, 0.15)[:k],
        q=q,
    )


def log_joint(smp):
    """Log density of the whole state (parameters and latents), written out plainly."""
    s, d, p = smp.s, smp.d, smp.p
    norm = stats.norm.logpdf

    def ig(v, prior):
        return stats.invgamma.logpdf(v, prior[0], scale=prior[1])

    out = norm(s.q, s.theta[d.system_idx] + s.beta[d.item_idx], np.sqrt(s.sigma2)).sum()
    out += norm(s.theta, s.mu_theta, np.sqrt(s.tau2_theta)).sum()
    out += norm(s.beta, s.m[d.item_bucket], np.sqrt(s.tau2_beta)).sum()
    out += norm(s.mu_theta, p.mu_theta_mean, p.mu_theta_sd) + norm(s.m, 0, p.bucket_sd).sum()
    out += ig(s.sigma2, p.sigma) + ig(s.tau2_theta, p.tau_theta) + ig(s.tau2_beta, p.tau_beta)
    if smp.content != "none":
        has = smp.has_ratings
        link = s.mu_zeta + s.rho * s.theta[has]
        if smp.content == "gp":
            cov = s.tau2_zeta * correlation(d.family[has], d.log_size[has], s.eps, s.ell)
            out += stats.multivariate_normal.logpdf(s.zeta[has], link, cov)
            out += stats.beta.logpdf(s.eps, *p.eps) + stats.lognorm.logpdf(s.ell, p.log_ell_sd)
        else:
            out += norm(s.zeta[has], link, np.sqrt(s.tau2_zeta)).sum()
        out += ig(s.tau2_zeta, p.tau_zeta)
        out += norm(s.mu_zeta, 0, p.mu_zeta_sd) + norm(s.rho, 0, p.rho_sd)
    r = smp.rated_idx
    out += norm(s.ystar[r], s.q[r] + s.zeta[d.system_idx[r]], 1.0).sum()
    out += norm(s.log_gap, 0, p.log_gap_sd).sum()
    k = d.obs_k
    out += norm(s.xstar, s.a[k] + s.lam[k] * s.q[d.obs_r], np.sqrt(s.psi2[k])).sum()
    out += norm(s.a, 0, p.a_sd).sum() + norm(s.lam, 0, p.lam_sd).sum()
    out += ig(s.psi2[~d.binary], p.psi).sum()
    return out


def test_q_update_matches_a_grid():
    smp = _small_sampler()
    precision, total = smp.measurements()
    r = int(smp.rated_idx[0])
    s, d = smp.s, smp.d
    # brute force: evaluate the unnormalised conditional of q_r on a grid
    grid = np.linspace(-6, 8, 20_001)
    logp = stats.norm.logpdf(grid, s.theta[d.system_idx[r]] + s.beta[d.item_idx[r]], s.sigma2**0.5)
    logp += stats.norm.logpdf(s.ystar[r], grid + s.zeta[d.system_idx[r]], 1.0)
    for e in np.flatnonzero(d.obs_r == r):
        k = d.obs_k[e]
        logp += stats.norm.logpdf(s.xstar[e], s.a[k] + s.lam[k] * grid, s.psi2[k] ** 0.5)
    w = np.exp(logp - logp.max())
    w /= w.sum()
    mean = (w * grid).sum()
    var = (w * (grid - mean) ** 2).sum()
    prior_mean = s.theta[d.system_idx[r]] + s.beta[d.item_idx[r]]
    prec = 1 / s.sigma2 + precision[r]
    assert np.isclose((prior_mean / s.sigma2 + total[r]) / prec, mean, atol=1e-4)
    assert np.isclose(1 / prec, var, rtol=1e-3)


def test_theta_with_q_integrated_out_matches_linear_algebra():
    smp = _small_sampler()
    s, d = smp.s, smp.d
    precision, total = smp.measurements()
    prec, num = smp.theta_conditional(precision, total)
    j = 0
    rows = np.flatnonzero(d.system_idx == j)
    # Joint Gaussian in (theta_j, q_r for r in rows). Build its precision matrix and
    # linear term, then integrate the q's out with a Schur complement.
    n = len(rows)
    big = np.zeros((n + 1, n + 1))
    lin = np.zeros(n + 1)
    big[0, 0] = 1 / s.tau2_theta
    lin[0] = s.mu_theta / s.tau2_theta
    if smp.has_ratings[j]:
        big[0, 0] += s.rho**2 / s.tau2_zeta
        lin[0] += s.rho * (s.zeta[j] - s.mu_zeta) / s.tau2_zeta
    for t, r in enumerate(rows, start=1):
        beta = s.beta[d.item_idx[r]]
        # (q - theta - beta)^2 / sigma^2
        big[0, 0] += 1 / s.sigma2
        big[t, t] += 1 / s.sigma2
        big[0, t] = big[t, 0] = -1 / s.sigma2
        lin[0] -= beta / s.sigma2
        lin[t] += beta / s.sigma2
        # what y* and x* say about q_r
        big[t, t] += precision[r]
        lin[t] += total[r]
    schur = big[0, 0] - big[0, 1:] @ np.linalg.solve(big[1:, 1:], big[1:, 0])
    lin_marg = lin[0] - big[0, 1:] @ np.linalg.solve(big[1:, 1:], lin[1:])
    assert np.isclose(prec[j], schur)
    assert np.isclose(num[j], lin_marg)


@pytest.mark.parametrize("content", ["none", "linked", "gp"])
def test_shift_moves_have_the_right_gaussian_conditional(content):
    smp = _small_sampler(content)
    base = log_joint(smp)
    moves = [(smp.location_conditional, "apply_location")]
    if content != "none":
        moves.append((smp.content_conditional, "apply_content"))
    for conditional, apply in moves:
        prec, num = conditional()
        for c in [-0.4, 0.15, 0.6]:
            moved = copy.deepcopy(smp)
            getattr(moved, apply)(c)
            # translations have Jacobian 1, so the change in log density is the conditional
            assert np.isclose(log_joint(moved) - base, -0.5 * prec * c**2 + num * c, atol=1e-8)


@pytest.mark.parametrize("content", ["none", "linked", "gp"])
def test_stretch_density_matches_the_joint(content):
    smp = _small_sampler(content)
    s, d = smp.s, smp.d
    base = log_joint(smp)
    # coordinates multiplied by g: q, theta, mu_theta, beta, m; variances by g^2;
    # every lam (and rho, if it's a parameter) divided by g
    power = d.n + len(d.systems) + 1 + len(d.items) + len(d.buckets) + 2 * 3 - len(d.scorers)
    if content != "none":
        power -= 1
    for h in [-0.2, 0.05, 0.3]:
        moved = copy.deepcopy(smp)
        moved.apply_stretch(float(np.exp(h)))
        want = log_joint(moved) + power * h - base
        got = smp.scale_log_density(h) - smp.scale_log_density(0.0)
        assert np.isclose(got, want, atol=1e-8)
    assert s.sigma2 > 0


def test_probit_rescaling_is_the_right_gamma():
    smp = _small_sampler()
    s, d = smp.s, smp.d
    k = d.obs_k
    resid = s.xstar - s.a[k] - s.lam[k] * s.q[d.obs_r]
    ssr = np.bincount(k, resid**2, minlength=len(d.scorers))
    shape, rate = smp.probit_scale_conditional(ssr)
    base = log_joint(smp)
    j = int(np.flatnonzero(d.binary)[0])
    n_j = (k == j).sum()
    for h in [-0.3, 0.1, 0.4]:
        g = np.exp(h)
        moved = copy.deepcopy(smp)
        moved.s.xstar[k == j] *= g
        moved.s.a[j] *= g
        moved.s.lam[j] *= g
        want = log_joint(moved) + (n_j + 2) * h - base
        # g^2 ~ Gamma(shape, rate), written as a density in h = log g
        got = 2 * h * shape[j] - rate[j] * (np.exp(2 * h) - 1)
        assert np.isclose(got, want, atol=1e-8)


def test_scorer_regression_matches_least_squares():
    # with lam well away from 0 the truncation doesn't matter, so the draws should
    # average to the usual Bayesian regression answer
    smp = _small_sampler()
    s, d, p = smp.s, smp.d, smp.p
    j = int(np.flatnonzero(~d.binary)[0])
    rows = d.obs_k == j
    x = np.column_stack([np.ones(rows.sum()), s.q[d.obs_r[rows]]])
    psi2 = s.psi2[j]
    prec = np.diag([1 / p.a_sd**2, 1 / p.lam_sd**2]) + x.T @ x / psi2
    mean = np.linalg.solve(prec, x.T @ s.xstar[rows] / psi2)
    draws = []
    for _ in range(4000):
        trial = copy.copy(smp)
        trial.s = copy.deepcopy(smp.s)
        trial.s.psi2 = s.psi2.copy()
        trial.update_scorers()
        draws.append([trial.s.a[j] / 1.0, trial.s.lam[j]])
    draws = np.array(draws)
    sd = np.sqrt(np.diag(np.linalg.inv(prec)))
    assert mean[1] / sd[1] > 4
    assert np.all(np.abs(draws.mean(axis=0) - mean) < 0.1 * sd)


# The Fisher information formulas


def _numeric_information(q, a, lam, psi, lower, upper, h=1e-4):
    def loglik_parts(qq):
        mu = a + lam * qq
        p_low = stats.norm.cdf((lower - mu) / psi)
        p_high = stats.norm.sf((upper - mu) / psi)
        return mu, p_low, p_high

    total = 0.0
    mu0, pl0, ph0 = loglik_parts(q)
    _, pl1, ph1 = loglik_parts(q + h)
    _, pl2, ph2 = loglik_parts(q - h)
    total += pl0 * ((np.log(pl1) - np.log(pl2)) / (2 * h)) ** 2
    total += ph0 * ((np.log(ph1) - np.log(ph2)) / (2 * h)) ** 2
    if upper > lower:
        x = np.linspace(lower, upper, 20_001)
        dens = stats.norm.pdf(x, mu0, psi)
        score = lam * (x - mu0) / psi**2
        total += np.trapezoid(dens * score**2, x)
    return total


@pytest.mark.parametrize("q", [-2.0, 0.0, 1.0, 3.0])
def test_scorer_information_against_numbers(q):
    tobit = scorer_information(np.array([q]), 0.2, 0.3, 0.25, 0.0, 1.0)[0]
    assert np.isclose(tobit, _numeric_information(q, 0.2, 0.3, 0.25, 0.0, 1.0), rtol=1e-4)
    probit = scorer_information(np.array([q]), -0.5, 1.2, 1.0, 0.0, 0.0)[0]
    assert np.isclose(probit, _numeric_information(q, -0.5, 1.2, 1.0, 0.0, 0.0), rtol=1e-4)


def test_rating_information_against_numbers():
    cut = np.array([0.0, 0.7, 1.2, 2.0])
    q = np.array([-1.0, 0.5, 2.5])
    edges = np.concatenate([[-np.inf], cut, [np.inf]])
    h = 1e-5
    for i, qq in enumerate(q):
        probs = np.diff(ndtr(edges - qq))
        dprob = (np.diff(ndtr(edges - qq - h)) - np.diff(ndtr(edges - qq + h))) / (2 * h)
        want = np.sum(dprob**2 / probs)
        assert np.isclose(rating_information(q, cut)[i], want, rtol=1e-5)


def test_expected_rating_matches_simulation():
    cut = np.array([0.0, 0.7, 1.2, 2.0])
    rng = np.random.default_rng(7)
    for q in [-0.5, 1.0, 2.5]:
        ys = 1 + (q + rng.standard_normal(200_000)[:, None] > cut).sum(axis=1)
        sim = ((ys - 1) / 4 * 100).mean()
        assert abs(expected_rating(np.array([q]), cut)[0] - sim) < 0.3


# The whole sampler on simulated data


def test_sampler_recovers_simulated_parameters():
    rng = np.random.default_rng(11)
    md = toy_design(
        rng, n_systems=6, n_items=60, rated_systems=6, rated_items=30, n_tobit=3, n_probit=2
    )
    truth = _hand_truth(md, rng)
    md = simulate(md, truth, rng)
    post = fit(md, chains=2, warmup=400, draws=600, seed=1, content="linked", q_every=5)
    for name in ["lam", "a", "cut", "theta"]:
        draws = post.flat(name)
        true = getattr(truth, name)
        if name == "cut":
            draws, true = draws[:, 1:], true[1:]  # gamma_1 is fixed at 0
        z = (draws.mean(axis=0) - true) / draws.std(axis=0)
        assert np.all(np.abs(z) < 3.5), (name, z)
    # the expected 0-100 rating of each system, worked out from the true q
    want = np.array(
        [
            expected_rating(truth.q + truth.zeta[md.system_idx], truth.cut)[
                md.system_idx == s
            ].mean()
            for s in range(len(md.systems))
        ]
    )
    score = post.flat("score")
    lo, hi = np.quantile(score, [0.005, 0.995], axis=0)
    assert np.all((want > lo - 2) & (want < hi + 2))
    assert max(rhat(post.draws["lam"][..., j]) for j in range(len(md.scorers))) < 1.1


@pytest.mark.parametrize("content", ["linked", "gp"])
def test_fit_is_reproducible(content):
    rng = np.random.default_rng(12)
    md = toy_design(rng)
    md = simulate(md, _hand_truth(md, rng), rng)
    one = fit(md, chains=2, warmup=20, draws=30, seed=5, content=content)
    two = fit(md, chains=2, warmup=20, draws=30, seed=5, content=content)
    other = fit(md, chains=2, warmup=20, draws=30, seed=6, content=content)
    assert np.array_equal(one.draws["theta"], two.draws["theta"])
    assert np.array_equal(one.q, two.q)
    assert not np.array_equal(one.draws["theta"], other.draws["theta"])


def test_scorer_loglik_matches_scipy():
    smp = _small_sampler()
    s, d = smp.s, smp.d
    got = smp.scorer_loglik(s.a, s.lam, np.sqrt(s.psi2))
    want = np.zeros(len(d.scorers))
    for e in range(len(d.obs_k)):
        k = d.obs_k[e]
        mu = s.a[k] + s.lam[k] * s.q[d.obs_r[e]]
        sd = np.sqrt(s.psi2[k])
        if d.obs_status[e] == INSIDE:
            # the 1/sqrt(2 pi) is a constant, which the sampler leaves out
            want[k] += stats.norm.logpdf(d.obs_x[e], mu, sd) + 0.5 * np.log(2 * np.pi)
        elif d.obs_status[e] == 0:
            want[k] += stats.norm.logcdf(d.lower[k], mu, sd)
        else:
            want[k] += stats.norm.logsf(d.upper[k], mu, sd)
    assert np.allclose(got, want)


def test_sigma_with_q_integrated_out_matches_a_grid():
    smp = _small_sampler()
    s, d = smp.s, smp.d
    precision, total = smp.measurements()
    grid = np.linspace(-8, 10, 6001)

    def log_marginal(sigma2):
        # integrate q out numerically, response by response
        out = 0.0
        for r in range(d.n):
            logp = stats.norm.logpdf(
                grid, s.theta[d.system_idx[r]] + s.beta[d.item_idx[r]], np.sqrt(sigma2)
            )
            if smp.rated[r]:
                logp += stats.norm.logpdf(s.ystar[r], grid + s.zeta[d.system_idx[r]], 1.0)
            for e in np.flatnonzero(d.obs_r == r):
                k = d.obs_k[e]
                logp += stats.norm.logpdf(s.xstar[e], s.a[k] + s.lam[k] * grid, s.psi2[k] ** 0.5)
            top = logp.max()
            out += top + np.log(np.trapezoid(np.exp(logp - top), grid))
        shape, rate = smp.p.sigma
        return out + stats.invgamma.logpdf(sigma2, shape, scale=rate) + np.log(sigma2)

    h1, h2 = np.log(0.1), np.log(0.4)
    want = log_marginal(np.exp(h1)) - log_marginal(np.exp(h2))
    got = smp.sigma_log_target(h1, precision, total) - smp.sigma_log_target(h2, precision, total)
    assert np.isclose(got, want, atol=1e-4)


# The "gp" model: a kernel over systems for zeta


def test_kernel_over_systems():
    family = np.array([0, 0, 0, 1])
    log_size = np.array([0.0, 0.0, 1.0, 0.0])
    c = correlation(family, log_size, 0.3, 2.0)
    assert np.allclose(np.diag(c), 1.0)
    assert np.isclose(c[0, 1], 0.7)  # two variants of one base model
    assert np.isclose(c[0, 2], 0.7 * np.exp(-0.5 * (1.0 / 2.0) ** 2))  # same family, e times bigger
    assert c[0, 3] == 0.0 and c[2, 3] == 0.0  # another family
    assert np.linalg.eigvalsh(c).min() > 0
    assert np.allclose(correlation(family, log_size, 1.0, 2.0), np.eye(4))


def _check_quadratic(smp, get, put, big, lin):
    """The joint density, as a function of one block x, should be -x'Px/2 + b'x + const."""
    rng = np.random.default_rng(3)
    base = log_joint(smp)
    x0 = get(smp)
    for _ in range(3):
        delta = 0.3 * rng.standard_normal(len(x0))
        moved = copy.deepcopy(smp)
        put(moved, x0 + delta)
        got = -0.5 * delta @ big @ delta - x0 @ big @ delta + lin @ delta
        assert np.isclose(got, log_joint(moved) - base, atol=1e-8)


def test_gp_zeta_and_link_blocks_are_the_right_gaussians():
    smp = _small_sampler("gp")
    r = smp.rated_sys

    def put_zeta(m, x):
        m.s.zeta[r] = x

    def put_link(m, x):
        m.s.mu_zeta, m.s.rho = x

    _check_quadratic(smp, lambda m: m.s.zeta[r].copy(), put_zeta, *smp.zeta_block())
    link = (lambda m: np.array([m.s.mu_zeta, m.s.rho]), put_link)
    _check_quadratic(smp, *link, *smp.link_block())


def test_gp_theta_with_q_integrated_out_matches_linear_algebra():
    smp = _small_sampler("gp")
    s, d = smp.s, smp.d
    precision, total = smp.measurements()
    got_big, got_lin = smp.theta_block(*smp.theta_conditional(precision, total))
    # Joint Gaussian in (theta_R, every q_r of those systems): build its precision matrix
    # and linear term, with the zeta prior coupling the thetas, then integrate the q's out.
    rated = smp.rated_sys
    rows = [np.flatnonzero(d.system_idx == j) for j in rated]
    n_r, n_q = len(rated), sum(len(x) for x in rows)
    big = np.zeros((n_r + n_q, n_r + n_q))
    lin = np.zeros(n_r + n_q)
    kinv = np.linalg.inv(
        s.tau2_zeta * correlation(d.family[rated], d.log_size[rated], s.eps, s.ell)
    )
    big[:n_r, :n_r] = np.eye(n_r) / s.tau2_theta + s.rho**2 * kinv
    lin[:n_r] = s.mu_theta / s.tau2_theta + s.rho * kinv @ (s.zeta[rated] - s.mu_zeta)
    t = n_r
    for a, these in enumerate(rows):
        for row in these:
            beta = s.beta[d.item_idx[row]]
            big[a, a] += 1 / s.sigma2
            big[t, t] += 1 / s.sigma2 + precision[row]
            big[a, t] = big[t, a] = -1 / s.sigma2
            lin[a] -= beta / s.sigma2
            lin[t] += beta / s.sigma2 + total[row]
            t += 1
    off, rest = big[:n_r, n_r:], big[n_r:, n_r:]
    assert np.allclose(got_big, big[:n_r, :n_r] - off @ np.linalg.solve(rest, off.T))
    assert np.allclose(got_lin, lin[:n_r] - off @ np.linalg.solve(rest, lin[n_r:]))


def test_gp_with_eps_one_is_the_linked_model():
    smp = _small_sampler("gp")
    s = smp.s
    s.eps = 1.0
    r = smp.rated_sys
    big, lin = smp.zeta_block()
    resid = s.ystar[smp.rated_idx] - s.q[smp.rated_idx]
    # the linked model's update_content, written per system
    prec = 1 / s.tau2_zeta + smp.rated_per_sys[r]
    num = (s.mu_zeta + s.rho * s.theta[r]) / s.tau2_zeta
    num = num + np.bincount(smp.sys_rated, resid, minlength=smp.n_sys)[r]
    assert np.allclose(big, np.diag(prec))
    assert np.allclose(lin, num)


def test_gp_kernel_step_integrates_tau_out():
    smp = _small_sampler("gp")
    s, d, p = smp.s, smp.d, smp.p
    r = smp.rated_sys
    resid = s.zeta[r] - s.mu_zeta - s.rho * s.theta[r]
    grid = np.linspace(np.log(1e-4), np.log(1e4), 8001)  # log tau^2

    def want(u):
        # every term of the joint density with tau^2, eps or ell in it, tau^2 integrated
        # out on a grid, plus the Jacobian of (eps, ell) -> (logit eps, log ell)
        eps, ell = 1 / (1 + np.exp(-u[0])), np.exp(u[1])
        corr = correlation(d.family[r], d.log_size[r], eps, ell)
        logp = np.array(
            [
                stats.multivariate_normal.logpdf(resid, np.zeros(len(r)), np.exp(h) * corr)
                for h in grid
            ]
        )
        logp += stats.invgamma.logpdf(np.exp(grid), p.tau_zeta[0], scale=p.tau_zeta[1]) + grid
        top = logp.max()
        out = top + np.log(np.trapezoid(np.exp(logp - top), grid))
        out += stats.beta.logpdf(eps, *p.eps) + stats.lognorm.logpdf(ell, p.log_ell_sd)
        return out + np.log(eps * (1 - eps)) + np.log(ell)

    u1, u2 = np.array([-1.0, 0.3]), np.array([0.8, -0.5])
    got = smp.kernel_log_target(u1, resid) - smp.kernel_log_target(u2, resid)
    assert np.isclose(got, want(u1) - want(u2), atol=1e-4)


def test_gp_tau_conditional_matches_the_joint():
    smp = _small_sampler("gp")
    s = smp.s
    r = smp.rated_sys
    shape, rate = smp.tau_zeta_conditional(s.zeta[r] - s.mu_zeta - s.rho * s.theta[r])
    base = log_joint(smp)
    for v in [0.05, 0.3, 2.0]:
        moved = copy.deepcopy(smp)
        moved.s.tau2_zeta = v
        want = log_joint(moved) - base
        got = stats.invgamma.logpdf(v, shape, scale=rate) - stats.invgamma.logpdf(
            s.tau2_zeta, shape, scale=rate
        )
        assert np.isclose(got, want, atol=1e-8)


def test_gp_unrated_zeta_is_the_gaussian_conditional():
    smp = _small_sampler("gp")
    s, d = smp.s, smp.d
    mean, cov = smp.unrated_conditional()
    # condition the joint N(m, K) over all systems through its precision matrix instead
    k = s.tau2_zeta * correlation(d.family, d.log_size, s.eps, s.ell)
    prec = np.linalg.inv(k)
    m = s.mu_zeta + s.rho * s.theta
    u, r = smp.unrated_sys, smp.rated_sys
    want_cov = np.linalg.inv(prec[np.ix_(u, u)])
    want_mean = m[u] - want_cov @ prec[np.ix_(u, r)] @ (s.zeta[r] - m[r])
    assert np.allclose(cov, want_cov)
    assert np.allclose(mean, want_mean)
    # system 7 is an unrated copy of the rated system 1, so rating 1 tells me about it;
    # systems 4 and 5 are a family with nothing rated, so they keep their prior spread
    var = dict(zip(u.tolist(), np.diag(cov), strict=True))
    assert var[7] < k[7, 7] - 1e-6
    assert np.isclose(var[4], k[4, 4]) and np.isclose(var[5], k[5, 5])
