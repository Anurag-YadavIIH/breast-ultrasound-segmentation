"""Delay-and-sum (DAS) beamforming for plane-wave channel data, with coherent compounding.

For every image pixel and every element: compute the round-trip delay, read the element's
analytic (complex) signal at that delay by linear interpolation, weight it with the receive
apodization, and add. Summing complex values keeps the phase, so compounding over angles
(adding complex images) is coherent. The envelope is the magnitude at the very end.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.signal import hilbert

from sonoseg.beamform.simulate import Probe, transmit_delay

F64 = npt.NDArray[np.float64]
C128 = npt.NDArray[np.complex128]


def analytic(rf: F64) -> C128:
    """Analytic signal per element: rf + j * Hilbert(rf). Its magnitude is the envelope.

    Why before beamforming: interpolating the complex signal keeps the phase correct between
    samples, and the final magnitude needs no separate envelope step per angle.
    """
    return np.asarray(hilbert(rf, axis=1))


def hann_apodization(x: F64, z: F64, xe: float, f_number: float) -> F64:
    """Receive weight of element xe for pixels (x, z): Hann window over an aperture of width
    z / f_number centred on the pixel, so the aperture grows with depth (constant F-number)."""
    width = z / f_number
    u = (x - xe) / width
    return np.where(np.abs(u) <= 0.5, np.cos(np.pi * u) ** 2, 0.0)


def das(
    iq: C128, probe: Probe, theta: float, t_start: float, x: F64, z: F64, f_number: float
) -> C128:
    """Complex DAS image on the grid (z rows, x columns) for one transmit angle."""
    zz, xx = np.meshgrid(z, x, indexing="ij")
    t_tx = transmit_delay(xx, zz, theta, probe.c)
    out = np.zeros(zz.shape, np.complex128)
    n = iq.shape[1]
    for e, xe in enumerate(probe.x_elements):
        w = hann_apodization(xx, zz, xe, f_number)
        if not w.any():
            continue
        tau = t_tx + np.sqrt((xx - xe) ** 2 + zz**2) / probe.c
        pos = (tau - t_start) * probe.fs
        i0 = np.floor(pos).astype(np.int64)
        frac = pos - i0
        valid = (i0 >= 0) & (i0 + 1 < n) & (w > 0)
        i0c = np.clip(i0, 0, n - 2)
        sample = iq[e, i0c] * (1 - frac) + iq[e, i0c + 1] * frac  # linear interpolation
        out += np.where(valid, w * sample, 0)
    return out


def compound(
    rf_by_angle: list[F64],
    thetas: list[float],
    probe: Probe,
    t_start: float,
    x: F64,
    z: F64,
    f_number: float,
) -> C128:
    """Coherent compounding: the sum of the complex DAS images of every angle."""
    total = np.zeros((len(z), len(x)), np.complex128)
    for rf, th in zip(rf_by_angle, thetas, strict=True):
        total += das(analytic(rf), probe, th, t_start, x, z, f_number)
    return total


def log_compress(env: F64, dynamic_range_db: float = 60.0) -> F64:
    """20 log10(envelope / max), clipped to [-dynamic_range_db, 0] dB."""
    db = 20 * np.log10(np.maximum(env, 1e-12) / env.max())
    return np.asarray(np.maximum(db, -dynamic_range_db))
