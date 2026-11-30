"""Grouped cross-validation folds and leakage counting.

BUSI has no patient IDs, so near-duplicate clusters stand in for patients: every image of
a cluster goes into the same fold.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

Int = npt.NDArray[np.int64]


def grouped_folds(labels: Sequence[str], groups: Sequence[int], k: int, seed: int) -> Int:
    """Fold index per image; clusters never cross folds, classes stay roughly balanced.

    Why StratifiedGroupKFold: GroupKFold alone ignores class balance, and malignant is
    only about a quarter of BUSI, so a fold could end up with very few malignant images.
    """
    folds = np.full(len(labels), -1, dtype=np.int64)
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    x = np.zeros(len(labels))
    for fold, (_, test_idx) in enumerate(splitter.split(x, labels, groups)):
        folds[test_idx] = fold
    return folds


def naive_folds(labels: Sequence[str], k: int, seed: int) -> Int:
    """The split most papers use: stratified by class, blind to duplicates."""
    folds = np.full(len(labels), -1, dtype=np.int64)
    splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for fold, (_, test_idx) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        folds[test_idx] = fold
    return folds


def split_pairs(folds: Int, pairs: Sequence[tuple[int, int, int]]) -> int:
    """Duplicate pairs whose two images land in different folds.

    Each such pair leaks: when one image is in the test fold, its copy is in training.
    """
    return sum(1 for i, j, _ in pairs if folds[i] != folds[j])


def leaky_test_images(folds: Int, pairs: Sequence[tuple[int, int, int]]) -> int:
    """Images that, in their own test fold, have a near-duplicate in the training set."""
    leaky: set[int] = set()
    for i, j, _ in pairs:
        if folds[i] != folds[j]:
            leaky.update((i, j))
    return len(leaky)
