"""Filter registry: every preprocessing option, looked up by name with parameters from YAML.

Why a registry: configs name filters as strings, and the training code later asks for
"srad" or "clahe" without importing each module. Adding a filter means one line here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

from sonoseg.filters.anisotropic import anisotropic
from sonoseg.filters.base import U8, Filter
from sonoseg.filters.bilateral import bilateral
from sonoseg.filters.clahe import clahe
from sonoseg.filters.median import median
from sonoseg.filters.nlm import nlm
from sonoseg.filters.none import identity
from sonoseg.filters.srad import srad

REGISTRY: dict[str, Callable[..., U8]] = {
    "none": identity,
    "median": median,
    "bilateral": bilateral,
    "anisotropic": anisotropic,
    "srad": srad,
    "nlm": nlm,
    "clahe": clahe,
}

DESPECKLERS: tuple[str, ...] = ("median", "bilateral", "anisotropic", "srad", "nlm")


def get_filter(name: str, params: Mapping[str, Any] | None = None) -> Filter:
    """A ready-to-call filter with its parameters bound."""
    if name not in REGISTRY:
        raise KeyError(f"Unknown filter {name!r}; known: {sorted(REGISTRY)}")
    return partial(REGISTRY[name], **dict(params or {}))


def chain(*filters: Filter) -> Filter:
    """Apply filters left to right, e.g. chain(srad, clahe) = CLAHE after SRAD."""

    def run(image: U8) -> U8:
        for f in filters:
            image = f(image)
        return image

    return run
