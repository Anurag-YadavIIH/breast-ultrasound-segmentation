import numpy as np

from sonoseg.data import splits


def _toy() -> tuple[list[str], list[int], list[tuple[int, int, int]]]:
    rng = np.random.default_rng(0)
    labels = list(rng.choice(["benign", "malignant", "normal"], size=100, p=[0.55, 0.27, 0.18]))
    # Clusters of size 2 for the first 40 images: (0,1), (2,3), ...
    groups = [i // 2 if i < 40 else i for i in range(100)]
    pairs = [(i, i + 1, 3) for i in range(0, 40, 2)]
    for i, _, _ in pairs:
        labels[i + 1] = labels[i]
    return labels, groups, pairs


def test_grouped_folds_never_split_a_cluster() -> None:
    labels, groups, pairs = _toy()
    folds = splits.grouped_folds(labels, groups, k=5, seed=1)
    assert splits.split_pairs(folds, pairs) == 0
    assert splits.leaky_test_images(folds, pairs) == 0


def test_every_image_gets_a_fold() -> None:
    labels, groups, _ = _toy()
    folds = splits.grouped_folds(labels, groups, k=5, seed=1)
    assert set(folds.tolist()) == {0, 1, 2, 3, 4}


def test_grouped_folds_are_reproducible() -> None:
    labels, groups, _ = _toy()
    a = splits.grouped_folds(labels, groups, k=5, seed=7)
    b = splits.grouped_folds(labels, groups, k=5, seed=7)
    assert np.array_equal(a, b)


def test_naive_split_leaks() -> None:
    # With 20 random pairs and 5 folds, about 4 in 5 pairs should be split.
    labels, _, pairs = _toy()
    folds = splits.naive_folds(labels, k=5, seed=1)
    assert splits.split_pairs(folds, pairs) > 5


def test_leak_counters() -> None:
    folds = np.array([0, 1, 0, 0])
    pairs = [(0, 1, 2), (2, 3, 1)]
    assert splits.split_pairs(folds, pairs) == 1
    assert splits.leaky_test_images(folds, pairs) == 2
