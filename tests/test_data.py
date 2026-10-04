"""Checks that the data loads as expected and matches how the sample was drawn."""

import numpy as np

from evalmeasure.data import RATED_SYSTEMS, load, rating_to_100
from evalmeasure.design import check_rated_items_are_v1, inclusion_probabilities, strata


def test_table_shape():
    d = load()
    assert len(d.systems) == 19
    assert len(d.items) == 165
    assert d.n == 19 * 165
    assert d.scores.shape == (d.n, len(d.scorers))


def test_only_my_rated_systems_have_ratings():
    d = load()
    rated = {d.systems[s] for s in np.unique(d.system_idx[d.rated])}
    assert rated == set(RATED_SYSTEMS)
    assert d.rated.sum() == 350


def test_rating_scale():
    assert list(rating_to_100(np.array([1.0, 3.0, 5.0]))) == [0.0, 50.0, 100.0]


def test_strata_match_the_sampling_code():
    d = load()
    check_rated_items_are_v1(d)
    by = {s.bucket: s for s in strata(d)}
    # 67 items in v1, of which I rated 50.
    assert sum(s.population for s in by.values()) == 67
    assert sum(s.sampled for s in by.values()) == 50
    # The two small buckets were rated completely.
    assert by["structured_output"].fpc == 0.0
    assert by["summarisation"].fpc == 0.0


def test_inclusion_probabilities_add_up_to_50():
    # The design always picks exactly 50 items, so the expected sample size, the sum of
    # p_h * N_h, has to be 50 too. The bucket sizes add up to 67 like v1.
    pop = {"a": 15, "b": 14, "c": 12, "d": 12, "e": 8, "f": 6}
    p = inclusion_probabilities(pop)
    expected = sum(p[b] * n for b, n in pop.items())
    assert abs(expected - 50) < 1e-9
