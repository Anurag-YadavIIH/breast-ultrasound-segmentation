import numpy as np
import pytest

from sonoseg.eval.stats import (
    cluster_bootstrap_ci,
    detectable_difference,
    holm,
    sign_flip_test,
    verdict,
)


def test_holm_known_values() -> None:
    adj, rej = holm([0.01, 0.04, 0.03])
    # sorted 0.01, 0.03, 0.04 -> x3, x2, x1 = 0.03, 0.06, 0.04 -> made monotone: 0.03, 0.06, 0.06
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    assert rej == [True, False, False]


def test_sign_flip_detects_real_effect_and_not_noise() -> None:
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(150), 2)
    assert sign_flip_test(0.05 + rng.normal(0, 0.05, 300), clusters, 2000) < 0.001
    assert sign_flip_test(rng.normal(0, 0.05, 300), clusters, 2000) > 0.05


def test_cluster_bootstrap_wider_than_naive_for_duplicates() -> None:
    rng = np.random.default_rng(1)
    base = rng.normal(0.01, 0.05, 100)
    d = np.repeat(base, 4)  # every value appears 4 times: 4 copies of one scan
    clusters = np.repeat(np.arange(100), 4)
    lo, hi = cluster_bootstrap_ci(d, clusters, 2000)
    naive_half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    assert (hi - lo) / 2 > 1.5 * naive_half  # about 2x wider, as 4 copies are 1 piece of evidence
    assert lo < d.mean() < hi


def test_verdicts() -> None:
    assert verdict(0.01, (0.02, 0.05)).label == "changes Dice"
    assert verdict(0.3, (-0.01, 0.015)).label == "no meaningful change"
    assert verdict(0.3, (-0.03, 0.01)).label == "inconclusive"


def test_detectable_difference_shrinks_with_more_clusters() -> None:
    rng = np.random.default_rng(2)
    small = detectable_difference(rng.normal(0, 0.05, 100), np.arange(100), 0.05 / 3)
    big = detectable_difference(rng.normal(0, 0.05, 400), np.arange(400), 0.05 / 3)
    assert big < small
