"""BUSI dataset discovery and loading.

BUSI layout (Kaggle release):
    Dataset_BUSI_with_GT/
        benign/     benign (1).png, benign (1)_mask.png, benign (1)_mask_1.png, ...
        malignant/  ...
        normal/     ...   (masks exist but are empty)

Some images have more than one mask file (one per lesion). We merge them with a logical OR.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

CLASSES: tuple[str, ...] = ("benign", "malignant", "normal")

# Matches "benign (12)_mask.png" and "benign (12)_mask_1.png". Group 1 is the image stem.
_MASK_RE = re.compile(r"^(?P<stem>.+?)_mask(?:_\d+)?$", re.IGNORECASE)

U8 = npt.NDArray[np.uint8]
Bool = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Sample:
    """One BUSI image and every mask file that belongs to it."""

    sample_id: str  # e.g. "benign_12", unique across classes
    label: str  # benign / malignant / normal
    image_path: Path
    mask_paths: tuple[Path, ...] = field(default_factory=tuple)


def _sample_id(label: str, stem: str) -> str:
    # Why: "benign (12)" has a space and brackets, which are painful in CSVs and shells.
    number = re.search(r"\((\d+)\)", stem)
    return f"{label}_{number.group(1)}" if number else f"{label}_{stem.replace(' ', '_')}"


def find_class_dirs(root: Path) -> dict[str, Path]:
    """Find the benign/malignant/normal folders anywhere under root.

    Why search instead of a fixed path: Kaggle zips nest the folders at different depths,
    and the user should not have to move files around.
    """
    found: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if path.is_dir() and path.name.lower() in CLASSES and path.name.lower() not in found:
            if any(path.glob("*.png")):
                found[path.name.lower()] = path
    missing = set(CLASSES) - set(found)
    if missing:
        raise FileNotFoundError(f"No folder with PNGs for classes {sorted(missing)} under {root}")
    return found


def discover(root: Path) -> list[Sample]:
    """List every image with its mask files, sorted for a stable order."""
    samples: list[Sample] = []
    for label, folder in sorted(find_class_dirs(root).items()):
        images: dict[str, Path] = {}
        masks: dict[str, list[Path]] = {}
        for png in sorted(folder.glob("*.png")):
            match = _MASK_RE.match(png.stem)
            if match:
                masks.setdefault(match.group("stem"), []).append(png)
            else:
                images[png.stem] = png
        orphans = set(masks) - set(images)
        if orphans:
            raise ValueError(f"Mask files without an image in {folder}: {sorted(orphans)[:5]}")
        for stem, image_path in images.items():
            samples.append(
                Sample(
                    sample_id=_sample_id(label, stem),
                    label=label,
                    image_path=image_path,
                    mask_paths=tuple(sorted(masks.get(stem, []))),
                )
            )
    ids = [s.sample_id for s in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample ids; file naming differs from the BUSI convention")
    return sorted(samples, key=lambda s: (s.label, _natural_key(s.sample_id)))


def _natural_key(sample_id: str) -> tuple[str, int]:
    prefix, _, number = sample_id.rpartition("_")
    return (prefix, int(number)) if number.isdigit() else (sample_id, -1)


def read_png(path: Path, *, color: bool = False) -> U8:
    """Read a PNG as uint8.

    Why np.fromfile + imdecode: cv2.imread fails silently on Windows paths with
    non-ASCII characters, and returns None instead of raising.
    """
    buffer = np.fromfile(str(path), dtype=np.uint8)
    flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    image = cv2.imdecode(buffer, flag)
    if image is None:
        raise OSError(f"Could not decode image: {path}")
    return np.asarray(image, dtype=np.uint8)


def load_image(sample: Sample) -> U8:
    """Grayscale image. BUSI PNGs are stored as RGB, mostly with equal channels."""
    return read_png(sample.image_path)


def load_mask(sample: Sample, shape: tuple[int, int] | None = None) -> Bool:
    """Merge all mask files of a sample with a logical OR.

    Why OR and not keep separate lesions: the study segments "lesion vs background",
    so two lesions in one image are both foreground. The alternative (instance labels)
    would only matter for per-lesion metrics, which we do not report.

    Why threshold at 127: some mask PNGs are anti-aliased, so values are not only 0/255.
    If a mask file has a different size from the image, we raise, because resizing it
    would hide a real annotation problem. The audit reports such cases separately.
    """
    if shape is None:
        height, width = load_image(sample).shape[:2]
        shape = (height, width)
    merged = np.zeros(shape, dtype=bool)
    for mask_path in sample.mask_paths:
        mask = read_png(mask_path)
        if mask.shape != shape:
            raise ValueError(f"Mask {mask_path.name} is {mask.shape}, image is {shape}")
        merged |= mask > 127
    return merged
