import numpy as np

from sonoseg.metrics.segmentation import dice
from sonoseg.train.preprocess import geometry, to_network, to_original


def test_geometry_centres_the_image() -> None:
    g = geometry(300, 500)
    assert (g.side, g.top, g.left) == (500, 100, 0)


def test_padding_is_black_and_shape_kept() -> None:
    img = np.full((100, 200), 200, np.uint8)
    mask = np.zeros((100, 200), bool)
    net_img, net_mask, _ = to_network(img, mask, 64)
    assert net_img.shape == (64, 64) and net_mask.dtype == np.bool_
    assert net_img[0].max() == 0 and net_img[-1].max() == 0  # padded rows top and bottom
    assert net_img[32, 32] == 200


def test_mask_round_trip_keeps_the_lesion() -> None:
    mask = np.zeros((450, 600), bool)
    mask[150:300, 200:420] = True
    _, net_mask, g = to_network(np.zeros(mask.shape, np.uint8), mask, 256)
    back = to_original(net_mask, g)
    assert back.shape == mask.shape
    assert dice(back, mask) > 0.97  # only the 256 px resolution loss remains
