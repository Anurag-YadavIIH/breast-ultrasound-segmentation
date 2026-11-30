from pathlib import Path

import numpy as np
import pytest

from sonoseg.data.busi import discover, load_image, load_mask


def test_discovers_all_images_and_classes(busi_root: Path) -> None:
    samples = discover(busi_root)
    assert len(samples) == 20
    assert {s.label for s in samples} == {"benign", "malignant", "normal"}
    assert len({s.sample_id for s in samples}) == 20


def test_masks_are_not_counted_as_images(busi_root: Path) -> None:
    assert all("_mask" not in s.image_path.stem for s in discover(busi_root))


def test_multiple_masks_are_attached_and_merged(busi_root: Path) -> None:
    sample = next(s for s in discover(busi_root) if s.sample_id == "benign_5")
    assert [p.name for p in sample.mask_paths] == ["benign (5)_mask.png", "benign (5)_mask_1.png"]
    merged = load_mask(sample)
    singles = [
        load_mask(type(sample)(sample.sample_id, sample.label, sample.image_path, (p,)))
        for p in sample.mask_paths
    ]
    # OR merge: merged area equals the union, and each single lesion is inside it.
    assert np.array_equal(merged, singles[0] | singles[1])
    assert singles[0].sum() > 0 and singles[1].sum() > 0


def test_normal_masks_are_empty(busi_root: Path) -> None:
    for sample in discover(busi_root):
        if sample.label == "normal":
            assert not load_mask(sample).any()


def test_image_is_grayscale_uint8(busi_root: Path) -> None:
    img = load_image(discover(busi_root)[0])
    assert img.dtype == np.uint8 and img.ndim == 2


def test_mask_size_mismatch_raises(busi_root: Path) -> None:
    sample = discover(busi_root)[0]
    with pytest.raises(ValueError, match="Mask"):
        load_mask(sample, shape=(10, 10))


def test_missing_class_folder_raises(tmp_path: Path) -> None:
    (tmp_path / "benign").mkdir()
    with pytest.raises(FileNotFoundError):
        discover(tmp_path)


def test_non_ascii_path_reads(busi_root: Path, tmp_path: Path) -> None:
    # Why: cv2.imread returns None on Windows for non-ASCII paths; our reader must not.
    import shutil

    from sonoseg.data.busi import read_png

    src = discover(busi_root)[0].image_path
    dst = tmp_path / "données_ü" / "img.png"
    dst.parent.mkdir()
    shutil.copy(src, dst)
    assert read_png(dst).shape == read_png(src).shape
