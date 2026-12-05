"""Segmentation metrics at original image resolution: Dice, IoU, HD95.

Written in NumPy/SciPy rather than taken from MONAI so each line can be explained and tested
against hand-computed values.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy import ndimage

Bool = npt.NDArray[np.bool_]
NAN = float("nan")


def dice(pred: Bool, truth: Bool) -> float:
    """2|A and B| / (|A| + |B|). An empty prediction on a lesion image scores 0
    (PREREGISTRATION section 7); two empty masks score 1."""
    total = int(pred.sum()) + int(truth.sum())
    return 1.0 if total == 0 else 2.0 * float((pred & truth).sum()) / total


def iou(pred: Bool, truth: Bool) -> float:
    union = int((pred | truth).sum())
    return 1.0 if union == 0 else float((pred & truth).sum()) / union


def _surface(mask: Bool) -> Bool:
    """Boundary pixels: in the mask but with a 4-neighbour outside it."""
    eroded = ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(2, 1))
    return np.asarray(mask & ~eroded, dtype=bool)


def hd95(pred: Bool, truth: Bool) -> float:
    """95th-percentile symmetric Hausdorff distance in pixels.

    For every boundary pixel of the prediction, the distance to the nearest boundary pixel of
    the truth, and the other way round. Take the 95th percentile of each direction and report
    the larger (MONAI's convention). Why the 95th and not the maximum: one stray predicted
    pixel far away would otherwise decide the whole score.
    Returns nan if either mask is empty; the caller counts those images separately
    (PREREGISTRATION section 7).
    """
    if not pred.any() or not truth.any():
        return NAN
    sp, st = _surface(pred), _surface(truth)
    # distance_transform_edt gives, for each pixel, the distance to the nearest zero pixel;
    # passing ~surface makes every surface pixel a zero, i.e. distance to the nearest surface.
    dt_truth = ndimage.distance_transform_edt(~st)
    dt_pred = ndimage.distance_transform_edt(~sp)
    d_pred_to_truth = dt_truth[sp]
    d_truth_to_pred = dt_pred[st]
    return float(max(np.percentile(d_pred_to_truth, 95), np.percentile(d_truth_to_pred, 95)))
