"""Every filter: right shape and dtype, deterministic, sensible on simple images."""

import cv2
import numpy as np
import pytest
import yaml

from sonoseg.filters import DESPECKLERS, REGISTRY, chain, get_filter
from sonoseg.filters.srad import estimate_q0, srad, srad_step

CFG = yaml.safe_load(open("configs/filters.yaml", encoding="utf-8"))


def speckle(shape: tuple[int, int] = (160, 160), level: float = 110.0, seed: int = 0) -> np.ndarray:
    # Blurred Rayleigh: fully developed speckle with grains a few pixels wide.
    rng = np.random.default_rng(seed)
    raw = cv2.GaussianBlur(rng.rayleigh(1.0, shape).astype(np.float32), (0, 0), 1.5)
    return np.asarray(np.clip(raw / raw.mean() * level, 0, 255), dtype=np.uint8)


def speckle_index(img: np.ndarray) -> float:
    core = img[20:-20, 20:-20].astype(float)
    return float(core.std() / core.mean())


def test_config_names_every_registered_filter() -> None:
    assert set(CFG["filters"]) == set(REGISTRY)


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_shape_dtype_and_determinism(name: str) -> None:
    f = get_filter(name, CFG["filters"][name])
    img = speckle((90, 120))
    a, b = f(img), f(img)
    assert a.shape == img.shape and a.dtype == np.uint8
    assert np.array_equal(a, b)


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_rejects_non_uint8(name: str) -> None:
    with pytest.raises(ValueError):
        get_filter(name, CFG["filters"][name])(np.zeros((10, 10), np.float32))


@pytest.mark.parametrize("name", DESPECKLERS)
def test_despecklers_reduce_speckle(name: str) -> None:
    img = speckle()
    out = get_filter(name, CFG["filters"][name])(img)
    assert speckle_index(out) < speckle_index(img)


@pytest.mark.parametrize("name", DESPECKLERS)
def test_constant_image_is_unchanged(name: str) -> None:
    img = np.full((64, 64), 120, np.uint8)
    out = get_filter(name, CFG["filters"][name])(img)
    assert np.abs(out.astype(int) - 120).max() <= 1


def test_srad_keeps_mean_brightness() -> None:
    # The flux scheme conserves intensity, so the image mean barely moves.
    img = speckle()
    assert abs(float(srad(img).mean()) - float(img.mean())) < 1.5


def test_srad_does_not_smooth_across_a_strong_edge() -> None:
    img = np.full((60, 60), 40, np.uint8)
    img[:, 30:] = 200
    out = srad(img)
    assert out[:, 28].max() <= 45 and out[:, 31].min() >= 195


def test_srad_step_matches_hand_computed_value() -> None:
    # 3x3 image, centre pixel brighter. With q0 huge, c = 1 everywhere, so one step is plain
    # diffusion: centre moves by lam/4 * (sum of 4 neighbour differences).
    img = np.full((3, 3), 0.5, np.float32)
    img[1, 1] = 0.6
    out = srad_step(img, q0_sq=1e6, lam=0.5)
    assert out[1, 1] == pytest.approx(0.6 + 0.125 * 4 * (0.5 - 0.6), abs=1e-6)


def test_q0_estimate_ignores_black_background() -> None:
    img = (speckle() / 255).astype(np.float32)
    with_black = np.pad(img, ((0, 0), (0, 160)))  # half the image black
    assert estimate_q0(with_black) == pytest.approx(estimate_q0(img), rel=0.1)


def test_srad_rejects_unstable_lambda() -> None:
    with pytest.raises(ValueError):
        srad(speckle(), lam=1.5)


def test_clahe_spreads_the_histogram() -> None:
    img = np.clip(speckle(level=60), 0, 120).astype(np.uint8)  # narrow, dark histogram
    out = get_filter("clahe", CFG["filters"]["clahe"])(img)

    def spread(x: np.ndarray) -> float:
        return float(np.percentile(x, 95) - np.percentile(x, 5))

    assert spread(out) > spread(img)


def test_chain_order() -> None:
    img = speckle((80, 80))
    a = get_filter("median", {"ksize": 5})
    b = get_filter("clahe", CFG["filters"]["clahe"])
    assert np.array_equal(chain(a, b)(img), b(a(img)))


def test_unknown_filter() -> None:
    with pytest.raises(KeyError):
        get_filter("gaussian")
