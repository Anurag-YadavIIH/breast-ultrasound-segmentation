"""Build each arm's preprocessed image set once and cache it on disk.

For one arm: filter every study image at native resolution (Phase 2 filter), then pad to
square and resize to the network size. The result is a few tens of MB, so training reads it
straight into GPU memory and never touches the PNGs or the filters again.

Why cache: SRAD costs about 0.3 to 3 s per image, and 15 runs use each arm. Filtering once
instead of 15 times saves hours of Kaggle time. The cache file name contains a hash of
everything that affects its content, so a changed filter parameter can never reuse a stale cache.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from sonoseg.data.busi import Sample, load_image, load_mask
from sonoseg.filters import get_filter
from sonoseg.train.preprocess import Geometry, to_network

U8 = npt.NDArray[np.uint8]


@dataclass
class ArmData:
    sample_ids: list[str]
    labels: list[str]
    folds: npt.NDArray[np.int64]
    images: U8  # (N, S, S)
    masks: npt.NDArray[np.bool_]  # (N, S, S)
    geoms: list[Geometry]


def cache_key(filter_name: str, filter_params: dict[str, Any], size: int, ids: list[str]) -> str:
    blob = json.dumps(
        {"filter": filter_name, "params": filter_params, "size": size, "ids": ids},
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _one(job: tuple[Sample, str, dict[str, Any], int]) -> tuple[U8, U8, Geometry]:
    sample, fname, params, size = job
    raw = load_image(sample)
    mask = load_mask(sample, raw.shape)
    filtered = get_filter(fname, params)(raw)
    img, msk, g = to_network(filtered, mask, size)
    return img, msk.astype(np.uint8), g


def build_arm(
    samples: list[Sample],
    folds: dict[str, int],
    filter_name: str,
    filter_params: dict[str, Any],
    size: int,
    cache_dir: Path,
    workers: int = 1,
) -> ArmData:
    ids = [s.sample_id for s in samples]
    path = (
        cache_dir / f"{filter_name}_{size}_{cache_key(filter_name, filter_params, size, ids)}.npz"
    )
    if path.exists():
        z = np.load(path, allow_pickle=False)
        geoms = [Geometry(*map(int, row)) for row in z["geoms"]]
        return ArmData(
            list(z["ids"]), list(z["labels"]), z["folds"], z["images"], z["masks"], geoms
        )
    jobs = [(s, filter_name, filter_params, size) for s in samples]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            out = list(pool.map(_one, jobs, chunksize=4))
    else:
        out = [_one(j) for j in jobs]
    data = ArmData(
        ids,
        [s.label for s in samples],
        np.array([folds[i] for i in ids], dtype=np.int64),
        np.stack([o[0] for o in out]),
        np.stack([o[1] for o in out]).astype(bool),
        [o[2] for o in out],
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        ids=np.array(data.sample_ids),
        labels=np.array(data.labels),
        folds=data.folds,
        images=data.images,
        masks=data.masks,
        geoms=np.array([[g.height, g.width, g.side, g.top, g.left] for g in data.geoms]),
    )
    tmp.replace(
        path
    )  # Why rename at the end: a half-written cache is never mistaken for a full one
    return data
