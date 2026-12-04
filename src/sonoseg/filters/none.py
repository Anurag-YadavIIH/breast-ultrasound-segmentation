"""The raw arm: no filtering. A filter in its own right so every arm runs the same code path."""

from sonoseg.filters.base import U8, check_input


def identity(image: U8) -> U8:
    check_input(image)
    return image.copy()
