"""A small pulse-echo simulator for plane-wave channel data. SIMULATED DATA, not a scanner.

Model: each scatterer is a point that reflects the transmitted pulse with amplitude a. For a
plane wave steered by angle theta, the echo of scatterer s on element e arrives at
    tau = (z cos(theta) + x sin(theta)) / c  +  sqrt((x - x_e)^2 + z^2) / c
(transmit: the flat wavefront passes the origin at t = 0; receive: straight path back).
The trace of element e is the sum over scatterers of a * p(t - tau), p a Gaussian-modulated
cosine. Not modelled: attenuation, element directivity, the element's own impulse response,
multiple scattering, noise. These are listed as limitations wherever results are reported.

Speed trick: instead of adding a pulse per scatterer (slow), each echo is placed as an impulse
on a 4x finer time grid, split between the two nearest samples by linear interpolation, then
the whole trace is convolved with the pulse in one FFT and downsampled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.signal import fftconvolve

F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Probe:
    n_elements: int = 128
    pitch: float = 0.3e-3  # m
    fc: float = 5.0e6  # Hz
    bandwidth: float = 0.6  # fractional, -6 dB
    fs: float = 40e6  # Hz
    c: float = 1540.0  # m/s

    @property
    def x_elements(self) -> F64:
        """Element centres, symmetric about x = 0."""
        return np.asarray(
            (np.arange(self.n_elements) - (self.n_elements - 1) / 2) * self.pitch, dtype=np.float64
        )

    @property
    def wavelength(self) -> float:
        return self.c / self.fc


def pulse(probe: Probe, fs: float) -> tuple[F64, F64]:
    """(t, p): Gaussian-modulated cosine sampled at fs.

    The -6 dB bandwidth B*fc fixes the Gaussian's width in frequency; its width in time is the
    reciprocal: sigma_t = 1 / (2 pi sigma_f), with sigma_f = B fc / (2 sqrt(2 ln 2)).
    """
    sigma_f = probe.bandwidth * probe.fc / (2 * np.sqrt(2 * np.log(2)))
    sigma_t = 1 / (2 * np.pi * sigma_f)
    t = np.arange(-4 * sigma_t, 4 * sigma_t, 1 / fs)
    return t, np.exp(-(t**2) / (2 * sigma_t**2)) * np.cos(2 * np.pi * probe.fc * t)


def transmit_delay(x: F64 | float, z: F64 | float, theta: float, c: float) -> F64:
    """Time for the steered plane wave to reach (x, z), measured from when it passes (0, 0)."""
    return np.asarray((np.asarray(z) * np.cos(theta) + np.asarray(x) * np.sin(theta)) / c)


def time_axis(probe: Probe, z_max: float, x_span: float) -> tuple[float, int]:
    """(t_start, n_samples) long enough for every echo from depths up to z_max."""
    aperture = probe.n_elements * probe.pitch
    t_start = -(x_span + aperture) / probe.c  # steered waves can reach shallow points "early"
    t_end = (2 * z_max + 2 * (x_span + aperture)) / probe.c
    return t_start, int(np.ceil((t_end - t_start) * probe.fs))


def simulate(
    probe: Probe,
    sx: F64,
    sz: F64,
    amp: F64,
    theta: float,
    t_start: float,
    n_samples: int,
    upsample: int = 4,
) -> F64:
    """Channel data, shape (n_elements, n_samples), for one plane-wave transmit."""
    fs_hi = probe.fs * upsample
    n_hi = n_samples * upsample
    tt = transmit_delay(sx, sz, theta, probe.c)
    _, p = pulse(probe, fs_hi)
    half = len(p) // 2
    rf = np.zeros((probe.n_elements, n_samples))
    for e, xe in enumerate(probe.x_elements):
        tau = tt + np.sqrt((sx - xe) ** 2 + sz**2) / probe.c
        pos = (tau - t_start) * fs_hi
        i0 = np.floor(pos).astype(np.int64)
        frac = pos - i0
        ok = (i0 >= 0) & (i0 + 1 < n_hi)
        # Linear split of each impulse between the two nearest fine samples: a fractional delay.
        impulses = np.bincount(i0[ok], weights=amp[ok] * (1 - frac[ok]), minlength=n_hi)
        impulses += np.bincount(i0[ok] + 1, weights=amp[ok] * frac[ok], minlength=n_hi)
        trace = fftconvolve(impulses[:n_hi], p, mode="full")[half : half + n_hi]
        rf[e] = trace[::upsample]
    return rf


def speckle_phantom(
    rng: np.random.Generator,
    x_range: tuple[float, float],
    z_range: tuple[float, float],
    density: float,
    cysts: list[tuple[float, float, float]],
) -> tuple[F64, F64, F64]:
    """Uniformly placed scatterers with Gaussian amplitudes; none inside the cysts (anechoic).

    Why Gaussian amplitudes and random positions: many such scatterers per resolution cell give
    a Rayleigh-distributed envelope, i.e. fully developed speckle (Phase 1 notes).
    Units: metres for positions; density per square metre.
    """
    area = (x_range[1] - x_range[0]) * (z_range[1] - z_range[0])
    n = rng.poisson(density * area)
    sx = rng.uniform(*x_range, n)
    sz = rng.uniform(*z_range, n)
    keep = np.ones(n, bool)
    for cx, cz, r in cysts:
        keep &= (sx - cx) ** 2 + (sz - cz) ** 2 > r**2
    return sx[keep], sz[keep], rng.normal(0, 1, keep.sum())
