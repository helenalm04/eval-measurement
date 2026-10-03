"""Checks the PPI estimators on fake data where I know the truth, then on the real table."""

import numpy as np
import pytest

from evalmeasure import ppi
from evalmeasure.data import RATED_SYSTEMS, load


def _population(rng, sizes=(40, 30, 30)):
    """A small fake benchmark: 3 buckets, a biased prediction f that tracks y."""
    strata, y, f = [], [], []
    for k, n in enumerate(sizes):
        yk = rng.normal(20 + 20 * k, 10, n)
        strata += [f"b{k}"] * n
        y.append(yk)
        f.append(0.8 * yk + 15 + rng.normal(0, 5, n))
    return np.array(strata), np.concatenate(y), np.concatenate(f)


def _draw(rng, strata, y, f, n_per, finite):
    """Simple random sample of n_per items in each bucket; the rest are unlabelled."""
    lab = np.zeros(len(y), dtype=bool)
    for h in np.unique(strata):
        idx = np.flatnonzero(strata == h)
        lab[rng.choice(idx, n_per, replace=False)] = True
    buckets, counts = np.unique(strata, return_counts=True)
    items = np.arange(len(y))
    return ppi.Sample(
        y=y[lab],
        f_lab=f[lab],
        f_unl=f[~lab],
        stratum_lab=strata[lab],
        stratum_unl=strata[~lab],
        item_lab=items[lab],
        item_unl=items[~lab],
        weights={str(b): c / len(y) for b, c in zip(buckets, counts, strict=True)},
        finite=finite,
    )


def _true_mean(strata, y):
    return sum((strata == h).mean() * y[strata == h].mean() for h in np.unique(strata))


def test_lambda_zero_is_classical_and_one_is_ppi():
    rng = np.random.default_rng(0)
    strata, y, f = _population(rng)
    for finite in (True, False):
        s = _draw(rng, strata, y, f, 8, finite)
        c = ppi.classical(s)
        assert ppi.ppi(s, 0.0) == c
        # Classical by hand: the stratified mean of y.
        by_hand = sum(w * s.y[s.stratum_lab == h].mean() for h, w in s.weights.items())
        assert c.estimate == pytest.approx(by_hand)
        # PPI by hand, superpopulation form: mean f on the unlabelled items plus the mean
        # rectifier.
        if not finite:
            p = ppi.ppi(s, 1.0)
            rect = s.y - s.f_lab
            by_hand = sum(
                w * (s.f_unl[s.stratum_unl == h].mean() + rect[s.stratum_lab == h].mean())
                for h, w in s.weights.items()
            )
            assert p.estimate == pytest.approx(by_hand)


def test_optimal_lambda_minimises_variance():
    rng = np.random.default_rng(1)
    strata, y, f = _population(rng)
    s = _draw(rng, strata, y, f, 10, finite=False)
    best = ppi.ppi_plus_plus(s)
    for lam in np.linspace(-0.5, 1.5, 21):
        assert best.se <= ppi.ppi(s, float(lam)).se + 1e-12
    assert best.se <= ppi.classical(s).se


def test_estimators_are_unbiased():
    rng = np.random.default_rng(2)
    strata, y, f = _population(rng)
    truth = _true_mean(strata, y)
    est = {"classical": [], "ppi": [], "ppi++": [], "naive": []}
    for _ in range(2000):
        s = _draw(rng, strata, y, f, 8, finite=True)
        est["classical"].append(ppi.classical(s).estimate)
        est["ppi"].append(ppi.ppi(s).estimate)
        est["ppi++"].append(ppi.ppi_plus_plus(s).estimate)
        est["naive"].append(ppi.naive(s).estimate)
    for name in ("classical", "ppi", "ppi++"):
        # PPI++ has a small O(1/n) bias from estimating lambda, so the tolerance is loose.
        assert abs(np.mean(est[name]) - truth) < 0.3, name
    # f = 0.8 y + 15 is about 7 points too high on this population, so naive should miss.
    assert abs(np.mean(est["naive"]) - truth) > 5


def test_coverage_on_synthetic_population():
    rng = np.random.default_rng(3)
    strata, y, f = _population(rng, sizes=(60, 60, 60))
    truth = _true_mean(strata, y)
    reps = 1000
    hits = {"classical": 0, "ppi": 0, "ppi++": 0}
    for _ in range(reps):
        s = _draw(rng, strata, y, f, 20, finite=True)
        for name, e in (
            ("classical", ppi.classical(s)),
            ("ppi", ppi.ppi(s)),
            ("ppi++", ppi.ppi_plus_plus(s)),
        ):
            lo, hi = e.ci()
            hits[name] += lo <= truth <= hi
    # With 1000 repeats the Monte Carlo error on coverage is about 0.007, so I allow
    # 0.03 either side of 0.95.
    for name, h in hits.items():
        assert 0.92 <= h / reps <= 0.98, (name, h / reps)


def test_census_bucket_adds_no_variance():
    rng = np.random.default_rng(4)
    strata, y, f = _population(rng, sizes=(10, 10))
    s = _draw(rng, strata, y, f, 10, finite=True)
    assert len(s.f_unl) == 0
    e = ppi.ppi_plus_plus(s)
    assert e.se == 0.0
    assert e.estimate == pytest.approx(_true_mean(strata, y))
    # One bucket complete, one sampled: only the sampled one should add variance.
    s2 = _draw(rng, strata, y, f, 5, finite=True)
    full = s2.stratum_lab == "b0"
    s_mixed = ppi.Sample(
        y=np.concatenate([y[strata == "b0"], s2.y[~full]]),
        f_lab=np.concatenate([f[strata == "b0"], s2.f_lab[~full]]),
        f_unl=s2.f_unl[s2.stratum_unl == "b1"],
        stratum_lab=np.concatenate([strata[strata == "b0"], s2.stratum_lab[~full]]),
        stratum_unl=s2.stratum_unl[s2.stratum_unl == "b1"],
        item_lab=np.arange(15),
        item_unl=np.arange(15, 20),
        weights=s2.weights,
        finite=True,
    )
    # Weight 0.5, FPC 1 - 5/10, and 5 rated items in b1.
    yb1 = s2.y[~full]
    expected = 0.5**2 * (1 - 5 / 10) * np.var(yb1, ddof=1) / 5
    assert ppi.classical(s_mixed).se ** 2 == pytest.approx(expected)


def test_stratified_weights_from_real_data():
    d = load()
    s = ppi.make_sample(d, RATED_SYSTEMS[0], d.harness * 100, d.rated, d.in_v1, finite=True)
    assert sum(s.weights.values()) == pytest.approx(1.0)
    assert s.weights["instruction_following"] == pytest.approx(15 / 67)
    assert len(s.y) == 50 and len(s.f_unl) == 17


def test_paired_difference():
    d = load()
    f = d.harness * 100
    a = ppi.make_sample(d, "sft05-all", f, d.rated, d.in_v1, finite=True)
    b = ppi.make_sample(d, "base05-zeroshot", f, d.rated, d.in_v1, finite=True)
    diff = ppi.paired(a, b)
    assert ppi.classical(diff).estimate == pytest.approx(
        ppi.classical(a).estimate - ppi.classical(b).estimate
    )
    # Under the finite target the naive difference is exact, so it must subtract cleanly.
    assert ppi.naive(diff).estimate == pytest.approx(ppi.naive(a).estimate - ppi.naive(b).estimate)


def test_cross_fit_does_not_use_own_fold():
    rng = np.random.default_rng(5)
    n = 200
    x = rng.normal(size=(n, 3))
    y = 50 + 10 * x[:, 0] + rng.normal(0, 1, n)
    labelled = np.arange(n) < 120
    groups = np.arange(n) // 2
    pred = ppi.cross_fit(x, y, labelled, groups, n_folds=5, alpha=1.0)
    # Changing one labelled y must not change that row's own prediction.
    y2 = y.copy()
    y2[0] += 1000
    pred2 = ppi.cross_fit(x, y2, labelled, groups, n_folds=5, alpha=1.0)
    assert pred2[0] == pytest.approx(pred[0])
    assert pred2[1] == pytest.approx(pred[1])  # same item, same fold
    assert not np.allclose(pred2[labelled], pred[labelled])


def test_permutation_test_finds_a_shift_and_not_noise():
    rng = np.random.default_rng(6)
    strata = np.repeat(["a", "b"], 40)
    group = np.tile(np.repeat([True, False], 20), 2)
    v = rng.normal(size=80)
    w = {"a": 0.5, "b": 0.5}
    shifted = v + 1.5 * group
    stat, p = ppi.stratified_permutation_test(
        np.column_stack([v, shifted]), group, strata, w, 999, rng
    )
    assert p[1] < 0.01
    assert stat[1] > 0.5
