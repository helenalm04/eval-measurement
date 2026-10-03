"""Prediction-powered inference (PPI) for a system's mean human score.

The harness is precise but biased, my ratings are unbiased but few. PPI uses the
harness on every item and corrects it with the ratings. Derivations in docs/ppi.md."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

from evalmeasure.data import Responses, rating_to_100

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class Sample:
    """Ratings and predictions for one system, split by rated and unrated items."""

    y: FloatArray
    f_lab: FloatArray
    f_unl: FloatArray
    stratum_lab: NDArray[np.str_]
    stratum_unl: NDArray[np.str_]
    item_lab: NDArray[np.int64]
    item_unl: NDArray[np.int64]
    weights: dict[str, float]
    finite: bool


@dataclass(frozen=True)
class Estimate:
    """A point estimate, its standard error, and the lambda used (0 if none)."""

    estimate: float
    se: float
    lam: float = 0.0

    def ci(self, level: float = 0.95) -> tuple[float, float]:
        """Normal-approximation interval."""
        z = NormalDist().inv_cdf(0.5 + level / 2)
        return self.estimate - z * self.se, self.estimate + z * self.se

    def width(self, level: float = 0.95) -> float:
        """Length of the interval."""
        lo, hi = self.ci(level)
        return hi - lo


@dataclass(frozen=True)
class _Terms:
    """Var(lambda) = a - 2 * lambda * b + lambda**2 * c, summed over buckets."""

    a: float
    b: float
    c: float

    def variance(self, lam: float) -> float:
        # This can only dip below zero through rounding, so I clip it.
        return max(self.a - 2 * lam * self.b + lam**2 * self.c, 0.0)


def _var(x: FloatArray) -> float:
    # One value has no spread to estimate, so it counts as 0.
    return float(np.var(x, ddof=1)) if len(x) > 1 else 0.0


def _cov(x: FloatArray, z: FloatArray) -> float:
    return float(np.cov(x, z, ddof=1)[0, 1])


def _buckets(s: Sample) -> list[tuple[float, FloatArray, FloatArray, FloatArray]]:
    """(weight, y, f on rated, f on unrated) for each bucket with a nonzero weight."""
    out = []
    for h, w in sorted(s.weights.items()):
        if w == 0:
            continue
        lab = s.stratum_lab == h
        if lab.sum() < 2:
            raise ValueError(f"bucket {h} needs at least 2 rated items, has {lab.sum()}")
        unl = s.stratum_unl == h
        out.append((w, s.y[lab], s.f_lab[lab], s.f_unl[unl]))
    return out


def _terms(s: Sample) -> _Terms:
    """The a, b and c of the variance formula (docs/ppi.md, section 5)."""
    a = b = c = 0.0
    for w, y, fl, fu in _buckets(s):
        n, m = len(y), len(fu)
        if s.finite:
            # Difference estimator under SRS without replacement: the variance is that
            # of the residual y - lambda*f, times the FPC. f on unrated items is fixed.
            # Here the bucket size N_h is n + m.
            g = w**2 * (1 - n / (n + m)) / n
            a += g * _var(y)
            b += g * _cov(y, fl)
            c += g * _var(fl)
        else:
            a += w**2 * _var(y) / n
            if m == 0:
                continue  # nothing unrated in this bucket, so no PPI term
            b += w**2 * _cov(y, fl) / n
            c += w**2 * (_var(fl) / n + _var(fu) / m)
    return _Terms(a, b, c)


def _point(s: Sample, lam: float) -> float:
    """The stratified estimate for a given lambda."""
    total = 0.0
    for w, y, fl, fu in _buckets(s):
        if s.finite:
            target_f = float(np.concatenate([fl, fu]).mean())
        else:
            # With nothing unrated in the bucket the correction is just zero.
            target_f = float(fu.mean()) if len(fu) else float(fl.mean())
        total += w * (float(y.mean()) + lam * (target_f - float(fl.mean())))
    return total


def ppi(s: Sample, lam: float = 1.0) -> Estimate:
    """PPI with a fixed lambda. lam=1 is the original PPI, lam=0 is classical."""
    return Estimate(_point(s, lam), float(np.sqrt(_terms(s).variance(lam))), lam)


def classical(s: Sample) -> Estimate:
    """Stratified mean of the human scores. Ignores f completely."""
    return ppi(s, 0.0)


def optimal_lambda(s: Sample) -> float:
    """The lambda with the smallest variance, b / c, shared by all buckets."""
    t = _terms(s)
    return t.b / t.c if t.c > 0 else 0.0


def ppi_plus_plus(s: Sample) -> Estimate:
    """PPI++: PPI with the variance-minimising lambda plugged in."""
    return ppi(s, optimal_lambda(s))


def naive(s: Sample) -> Estimate:
    """Mean of f over the target items, ignoring my ratings. Biased on purpose."""
    est = var = 0.0
    for w, _, fl, fu in _buckets(s):
        f_all = np.concatenate([fl, fu])
        est += w * float(f_all.mean())
        if not s.finite:
            var += w**2 * _var(f_all) / len(f_all)
    return Estimate(est, float(np.sqrt(var)))


def paired(a: Sample, b: Sample) -> Sample:
    """Sample for the difference a - b, matched item by item."""
    same = (
        np.array_equal(a.item_lab, b.item_lab)
        and np.array_equal(a.item_unl, b.item_unl)
        and a.weights == b.weights
        and a.finite == b.finite
    )
    if not same:
        raise ValueError("the two samples are not on the same items")
    return Sample(
        y=a.y - b.y,
        f_lab=a.f_lab - b.f_lab,
        f_unl=a.f_unl - b.f_unl,
        stratum_lab=a.stratum_lab,
        stratum_unl=a.stratum_unl,
        item_lab=a.item_lab,
        item_unl=a.item_unl,
        weights=a.weights,
        finite=a.finite,
    )


def effective_extra_labels(classical_est: Estimate, other: Estimate, n: int) -> float:
    """How many extra ratings an estimator is worth compared with the classical one."""
    return n * (classical_est.se**2 / other.se**2 - 1)


def make_sample(
    data: Responses,
    system: str,
    f: FloatArray,
    labelled: BoolArray,
    target: BoolArray,
    finite: bool,
) -> Sample:
    """Build a Sample for one system from row masks."""
    rows = data.system_mask(system) & target
    lab = rows & labelled
    unl = rows & ~labelled
    if np.isnan(data.human[lab]).any():
        raise ValueError("some labelled rows have no human rating")
    order_l = np.argsort(data.item_idx[lab])
    order_u = np.argsort(data.item_idx[unl])
    buckets, counts = np.unique(data.bucket[rows], return_counts=True)
    weights = {str(h): int(c) / int(rows.sum()) for h, c in zip(buckets, counts, strict=True)}
    return Sample(
        y=rating_to_100(data.human[lab])[order_l],
        f_lab=f[lab][order_l],
        f_unl=f[unl][order_u],
        stratum_lab=data.bucket[lab][order_l],
        stratum_unl=data.bucket[unl][order_u],
        item_lab=data.item_idx[lab][order_l],
        item_unl=data.item_idx[unl][order_u],
        weights=weights,
        finite=finite,
    )


# A better f: a small ridge regression from the scorer vector to the human scale.


def features(data: Responses) -> FloatArray:
    """Scorer features for the ridge predictor, one row per response."""
    s = data.scores
    buckets = sorted(set(data.bucket.tolist()))
    # I leave out the first bucket, since the intercept already covers it.
    one_hot = np.stack([data.bucket == b for b in buckets[1:]], axis=1)
    x = np.column_stack(
        [data.harness, data.harness_ungated, np.nan_to_num(s, nan=0.0), np.isnan(s), one_hot]
    )
    return x.astype(np.float64)


@dataclass(frozen=True)
class Ridge:
    """A fitted ridge model. Predictions are clipped to the 0-100 scale."""

    mean: FloatArray
    scale: FloatArray
    intercept: float
    coef: FloatArray

    def predict(self, x: FloatArray) -> FloatArray:
        # np.clip's return type is too loose for mypy, so I name it here.
        out: FloatArray = np.clip(
            self.intercept + ((x - self.mean) / self.scale) @ self.coef, 0, 100
        )
        return out


def fit_ridge(x: FloatArray, y: FloatArray, alpha: float) -> Ridge:
    """Ridge on standardised columns, intercept not penalised."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    # A column that is constant in the training rows (a scorer that never fired, say)
    # would divide by zero. Leaving it unscaled is harmless, since it is all zeros
    # after centring.
    scale[scale == 0] = 1.0
    z = (x - mean) / scale
    coef = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return Ridge(mean, scale, float(y.mean()), coef)


def cross_fit(
    x: FloatArray,
    y: FloatArray,
    labelled: BoolArray,
    groups: NDArray[np.int64],
    n_folds: int = 10,
    alpha: float = 10.0,
    seed: int = 0,
) -> FloatArray:
    """Cross-fitted predictions, so no rating helps predict its own row."""
    rng = np.random.default_rng(seed)
    g = np.unique(groups[labelled])
    k = min(n_folds, len(g))
    fold_of = dict(zip(rng.permutation(g).tolist(), (np.arange(len(g)) % k).tolist(), strict=True))
    # Items with no labelled rows get -1, which is never a fold.
    fold = np.array([fold_of.get(int(i), -1) for i in groups])

    pred = np.zeros(len(y), dtype=np.float64)
    for j in range(k):
        train = labelled & (fold != j)
        model = fit_ridge(x[train], y[train], alpha)
        held = labelled & (fold == j)
        pred[held] = model.predict(x[held])
        pred[~labelled] += model.predict(x[~labelled]) / k
    return pred


# Checking the exchangeability that the bigger target needs.


def stratified_permutation_test(
    values: FloatArray,
    group: BoolArray,
    strata: NDArray[np.str_],
    weights: dict[str, float],
    n_perm: int,
    rng: np.random.Generator,
) -> tuple[FloatArray, FloatArray]:
    """Group minus rest within buckets, with a permutation p-value per column."""
    # This lets a 1-D array through as a single column.
    v = values.reshape(len(values), -1)

    def stat(g: BoolArray) -> FloatArray:
        out = np.zeros(v.shape[1])
        for h, w in weights.items():
            in_h = strata == h
            out += w * (v[in_h & g].mean(axis=0) - v[in_h & ~g].mean(axis=0))
        return out

    observed = stat(group)
    hits = np.zeros(v.shape[1])
    shuffled = group.copy()
    for _ in range(n_perm):
        for h in weights:
            idx = np.flatnonzero(strata == h)
            shuffled[idx] = rng.permutation(group[idx])
        # The small tolerance stops rounding from turning an exact tie into a miss.
        hits += np.abs(stat(shuffled)) >= np.abs(observed) - 1e-12
    # Counting the observed labels as one of the permutations, so p is never 0.
    p: FloatArray = (1 + hits) / (1 + n_perm)
    return observed, p
