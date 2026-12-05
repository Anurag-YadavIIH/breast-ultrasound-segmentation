"""The pre-registered statistics (PREREGISTRATION section 8).

Everything resamples near-duplicate clusters, not images, because images of one cluster are
not independent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats as sps

F64 = npt.NDArray[np.float64]


def _cluster_sums(d: F64, clusters: npt.NDArray[np.int64]) -> tuple[F64, F64]:
    ids, inverse = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inverse, weights=d, minlength=len(ids))
    counts = np.bincount(inverse, minlength=len(ids)).astype(float)
    return np.asarray(sums, np.float64), np.asarray(counts, np.float64)


def cluster_bootstrap_ci(
    d: F64, clusters: npt.NDArray[np.int64], n_boot: int = 10_000, seed: int = 20261130
) -> tuple[float, float]:
    """95 % percentile CI for the image-level mean of d, resampling clusters with replacement.

    Each resample draws K clusters (K = number of clusters) and computes the mean of d over all
    images in the drawn clusters, so large clusters keep their weight.
    """
    sums, counts = _cluster_sums(d, clusters)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def sign_flip_test(
    d: F64, clusters: npt.NDArray[np.int64], n_perm: int = 10_000, seed: int = 20261130
) -> float:
    """Two-sided p-value for mean(d) = 0 by flipping the sign of whole clusters.

    Idea: if the filter makes no difference, each cluster's difference is as likely to be
    positive as negative. Flipping signs at random builds the distribution of the mean under
    that assumption; p is how often a flipped mean is at least as far from 0 as the real one.
    The +1 in numerator and denominator counts the observed data as one permutation, so p is
    never exactly 0 (the smallest possible p is 1 / (n_perm + 1)).
    """
    sums, counts = _cluster_sums(d, clusters)
    total = counts.sum()
    observed = abs(sums.sum() / total)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(sums)))
    perm = np.abs((signs * sums).sum(axis=1) / total)
    return float((1 + np.sum(perm >= observed - 1e-12)) / (n_perm + 1))


def holm(pvalues: list[float], alpha: float = 0.05) -> tuple[list[float], list[bool]]:
    """Holm step-down adjusted p-values and reject decisions, in the input order.

    Sort p ascending; the k-th smallest (k from 0) is multiplied by (m - k); adjusted values
    are made non-decreasing so a later test can never look more significant than an earlier one.
    """
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[idx]))
        adjusted[idx] = running
    return [float(a) for a in adjusted], [bool(a < alpha) for a in adjusted]


@dataclass(frozen=True)
class Verdict:
    label: str  # "changes Dice", "no meaningful change" or "inconclusive"
    reason: str


def verdict(p_holm: float, ci: tuple[float, float], sesoi: float = 0.02) -> Verdict:
    """The three outcomes defined in PREREGISTRATION section 8."""
    if p_holm < 0.05:
        return Verdict("changes Dice", f"Holm-adjusted p = {p_holm:.4f} < 0.05")
    if -sesoi < ci[0] and ci[1] < sesoi:
        return Verdict("no meaningful change", f"95 % CI inside +/- {sesoi}")
    return Verdict("inconclusive", f"not significant and CI not inside +/- {sesoi}")


def detectable_difference(
    d: F64, clusters: npt.NDArray[np.int64], alpha: float, power: float = 0.8
) -> float:
    """Approximate difference with the given power at level alpha (two-sided), POST-HOC.

    Uses the standard error of the mean of cluster-mean differences, as section 8 states:
    MDE = (z(1 - alpha/2) + z(power)) * SD(cluster means) / sqrt(K).
    """
    sums, counts = _cluster_sums(d, clusters)
    cm = sums / counts
    se = cm.std(ddof=1) / np.sqrt(len(cm))
    return float((sps.norm.ppf(1 - alpha / 2) + sps.norm.ppf(power)) * se)
