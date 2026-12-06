"""Type stub for the compiled C++ extension (cpp/bindings.cpp)."""

import numpy as np
import numpy.typing as npt

def srad_iterations(
    image: npt.NDArray[np.float32], q0: float, iterations: int, lam: float, rho: float
) -> npt.NDArray[np.float32]: ...
def srad_step(
    image: npt.NDArray[np.float32], q0_sq: float, lam: float
) -> npt.NDArray[np.float32]: ...
