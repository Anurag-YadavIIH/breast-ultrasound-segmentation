from typing import Any

import pytest

torch = pytest.importorskip("torch")

from sonoseg.train.augment import augment  # noqa: E402


def batch() -> tuple[Any, Any]:
    img = torch.rand(4, 1, 32, 32)
    msk = (torch.rand(4, 1, 32, 32) > 0.7).float()
    return img, msk


def test_shapes_and_binary_mask() -> None:
    img, msk = batch()
    a, m = augment(img, msk, torch.Generator().manual_seed(0))
    assert a.shape == img.shape and m.shape == msk.shape
    assert set(m.flatten().tolist()) <= {0.0, 1.0}


def test_same_seed_same_result() -> None:
    img, msk = batch()
    a1, _ = augment(img, msk, torch.Generator().manual_seed(5))
    a2, _ = augment(img, msk, torch.Generator().manual_seed(5))
    assert torch.equal(a1, a2)


def test_pure_flip_is_exact() -> None:
    img, msk = batch()
    a, m = augment(
        img, msk, torch.Generator().manual_seed(0), flip_p=1.0, rotate_deg=0.0, scale=(1.0, 1.0)
    )
    assert torch.allclose(a, img.flip(-1), atol=1e-5)
    assert torch.equal(m, msk.flip(-1))
