from pathlib import Path

import numpy as np

from sonoseg.data import audit
from sonoseg.data.busi import discover, load_image, load_mask, read_png


def _by_id(root: Path) -> dict[str, int]:
    return {s.sample_id: k for k, s in enumerate(discover(root))}


def _dist(root: Path) -> np.ndarray:
    images = [load_image(s) for s in discover(root)]
    return audit.hamming_matrix(np.stack([audit.phash_bits(i) for i in images]))


def test_exact_duplicate_has_same_pixel_hash(busi_root: Path) -> None:
    s = {x.sample_id: x for x in discover(busi_root)}
    assert audit.pixel_sha256(load_image(s["benign_1"])) == audit.pixel_sha256(
        load_image(s["benign_2"])
    )
    assert audit.pixel_sha256(load_image(s["benign_1"])) != audit.pixel_sha256(
        load_image(s["benign_3"])
    )


def test_planted_near_duplicates_are_found(busi_root: Path) -> None:
    idx = _by_id(busi_root)
    pairs = {(i, j) for i, j, _ in audit.near_duplicate_pairs(_dist(busi_root), threshold=6)}
    for a, b in [("benign_1", "benign_2"), ("benign_1", "benign_3"), ("benign_4", "malignant_2")]:
        assert tuple(sorted((idx[a], idx[b]))) in pairs


def test_unrelated_images_are_not_paired(busi_root: Path) -> None:
    # 20 images, 4 planted pairs among 4 linked images: anything beyond that is a false positive.
    pairs = audit.near_duplicate_pairs(_dist(busi_root), threshold=6)
    assert len(pairs) <= 4


def test_hamming_matrix_is_symmetric_with_zero_diagonal() -> None:
    bits = np.random.default_rng(0).integers(0, 2, size=(5, 64)).astype(bool)
    d = audit.hamming_matrix(bits)
    assert np.array_equal(d, d.T) and not d.diagonal().any()


def test_cluster_is_transitive() -> None:
    # 0~1 and 1~2 means 0,1,2 share a cluster even though 0 and 2 were never paired.
    clusters = audit.cluster_pairs(5, [(0, 1, 2), (1, 2, 3)])
    assert clusters[0] == clusters[1] == clusters[2]
    assert len({clusters[0], clusters[3], clusters[4]}) == 3


def test_overlay_flags_coloured_marker(busi_root: Path) -> None:
    s = {x.sample_id: x for x in discover(busi_root)}
    marked = audit.overlay_score(read_png(s["malignant_1"].image_path, color=True))
    clean = audit.overlay_score(read_png(s["malignant_3"].image_path, color=True))
    assert marked.color_frac > 0.0005
    assert clean.color_frac == 0.0


def test_dice_edge_cases() -> None:
    empty = np.zeros((4, 4), bool)
    full = np.ones((4, 4), bool)
    assert audit.dice(empty, empty) == 1.0
    assert audit.dice(full, empty) == 0.0
    assert audit.dice(full, full) == 1.0


def test_alignment_detects_shifted_mask(busi_root: Path) -> None:
    s = {x.sample_id: x for x in discover(busi_root)}
    shifted = audit.alignment_score(load_image(s["benign_6"]), load_mask(s["benign_6"]))
    good = audit.alignment_score(load_image(s["benign_7"]), load_mask(s["benign_7"]))
    assert shifted.gain > 1.15 and abs(shifted.best_dx) >= 6
    assert good.gain < 1.15


def test_nonbinary_mask_fraction() -> None:
    raw = np.array([[0, 255], [128, 0]], dtype=np.uint8)
    assert audit.mask_value_stats(raw) == 0.25


def test_resize_mask_stays_binary() -> None:
    # Regression: passing INTER_NEAREST positionally to cv2.resize used the wrong method.
    mask = np.zeros((40, 50), bool)
    mask[10:30, 15:35] = True
    out = audit.resize_mask(mask, (33, 41))
    assert out.shape == (33, 41) and out.dtype == np.bool_
    assert 0.15 < out.mean() < 0.25


def test_glyph_detector_counts_text_not_speckle() -> None:
    import cv2

    from conftest import speckle_image

    rng = np.random.default_rng(3)
    clean = speckle_image(rng, (300, 400))
    text = clean.copy()
    cv2.putText(text, "RIGHT BREAST", (40, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1)
    # Why this pair: the speckle image already has saturated grains (clipped at 255),
    # which is what fooled the old blob count. The glyph detector must ignore them.
    assert audit.overlay_glyphs(text) >= 3 + audit.overlay_glyphs(clean)
    assert audit.overlay_glyphs(clean) < 3


def test_glyph_detector_ignores_long_bright_lines() -> None:
    import cv2

    img = np.full((200, 300), 90, np.uint8)
    cv2.line(img, (10, 100), (290, 110), 255, 2)  # a fascia-like bright line
    assert audit.overlay_glyphs(img) == 0


def test_wilson_interval() -> None:
    lo, hi = audit.wilson_interval(0, 60)
    assert lo == 0.0 and 0.0 < hi < 0.1
    lo, hi = audit.wilson_interval(30, 60)
    assert lo < 0.5 < hi
    assert audit.wilson_interval(0, 0) == (0.0, 1.0)
