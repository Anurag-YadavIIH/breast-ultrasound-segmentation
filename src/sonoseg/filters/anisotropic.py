"""Perona-Malik anisotropic diffusion (SimpleITK GradientAnisotropicDiffusion).

Diffusion is like heat spreading: each step moves a little intensity from bright to dark
neighbours. The conductance makes the flow small where the gradient is large, so smoothing
stops at edges. Why the gradient version and not CurvatureAnisotropicDiffusion: it is the
classic Perona-Malik scheme that SRAD was designed to improve on, so the comparison is direct.
Why time_step 0.125: ITK's stability limit for 2-D images is 0.25 / 2 = 0.125.
"""

import numpy as np
import SimpleITK as sitk

from sonoseg.filters.base import U8, check_input, to_float, to_u8


def anisotropic(
    image: U8, iterations: int = 10, conductance: float = 1.0, time_step: float = 0.125
) -> U8:
    check_input(image)
    img = sitk.GetImageFromArray(to_float(image))
    out = sitk.GradientAnisotropicDiffusion(  # type: ignore[no-untyped-call]
        img, timeStep=time_step, conductanceParameter=conductance, numberOfIterations=iterations
    )
    return to_u8(np.asarray(sitk.GetArrayFromImage(out)))
