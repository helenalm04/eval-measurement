import numpy as np

from evalmeasure.active import Linearised, greedy, predict_means, score_variance
from evalmeasure.data import rating_to_100
from evalmeasure.model import Priors, fit
from evalmeasure.simulate import draw_from_prior, simulate, toy_design


def _toy_linearised(rng):
    a = rng.normal(size=(4, 4))
    cov = a @ a.T + 0.5 * np.eye(4)
    return Linearised(
        cov=cov,
        slope=rng.uniform(5, 20, 4),
        weight=rng.uniform(0.1, 0.9, 12),
        system_idx=np.repeat(np.arange(4), 3),
    )


def _after(lin, chosen):
    """Posterior covariance after the chosen readings, by inverting the precision."""
    prec = np.linalg.inv(lin.cov)
    for r in chosen:
        e = np.zeros(len(lin.cov))
        e[lin.system_idx[r]] = 1.0
        prec += lin.weight[r] * np.outer(e, e)
    return Linearised(np.linalg.inv(prec), lin.slope, lin.weight, lin.system_idx)


def test_greedy_takes_the_best_reading_each_time():
    rng = np.random.default_rng(0)
    lin = _toy_linearised(rng)
    target = np.array([1.0, 1.0, 0.0, 1.0])
    free = np.ones(12, dtype=bool)
    free[[0, 5]] = False
    chosen = greedy(lin, 4, free, target)
    assert len(set(chosen)) == 4 and not set(chosen) & {0, 5}
    # replay by brute force: at each step, the pick has the lowest variance afterwards
    for t, pick in enumerate(chosen):
        before = chosen[:t]
        left = [r for r in range(12) if free[r] and r not in before]
        after = {r: score_variance(_after(lin, [*before, r]), target) for r in left}
        assert np.isclose(after[pick], min(after.values()))


def test_greedy_ignores_systems_it_does_not_care_about():
    rng = np.random.default_rng(1)
    lin = _toy_linearised(rng)
    # make system 2 independent of the rest, then give it no weight
    cov = lin.cov.copy()
    cov[2, :] = cov[:, 2] = 0.0
    cov[2, 2] = 5.0
    lin = Linearised(cov, lin.slope, lin.weight, lin.system_idx)
    chosen = greedy(lin, 6, np.ones(12, dtype=bool), np.array([1.0, 1.0, 0.0, 1.0]))
    assert not {6, 7, 8} & set(chosen)


def test_predicted_means_keep_the_revealed_ratings():
    rng = np.random.default_rng(2)
    md = toy_design(rng)
    md = simulate(md, draw_from_prior(md, Priors(), "linked", rng), rng)
    post = fit(md, chains=1, warmup=20, draws=40, seed=0, q_every=4)
    rows = {0: np.flatnonzero((md.system_idx == 0) & md.rated)}
    y = md.y
    everything = np.ones(md.n, dtype=bool)
    draws = predict_means(post, rows, y, everything, rng)[0]
    want = rating_to_100(y[rows[0]].astype(np.float64)).mean()
    assert np.allclose(draws, want)
    nothing = np.zeros(md.n, dtype=bool)
    assert predict_means(post, rows, y, nothing, rng)[0].std() > 0
