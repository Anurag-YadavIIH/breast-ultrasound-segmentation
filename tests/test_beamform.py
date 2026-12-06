"""Phase 7: simulator geometry, DAS focusing, envelope and metrics, checked against theory."""

import math

import numpy as np
import pytest

from sonoseg.beamform.das import analytic, compound, das, hann_apodization, log_compress
from sonoseg.beamform.metrics import cyst_cnr, fwhm, peak_sidelobe_db
from sonoseg.beamform.simulate import Probe, pulse, simulate, speckle_phantom, time_axis

MM = 1e-3
PROBE = Probe()


def test_echo_arrives_at_round_trip_time() -> None:
    # Point straight below the centre at 20 mm, 0 degree plane wave: the two centre elements
    # should see the echo after about 2 * 20 mm / c.
    t0, n = time_axis(PROBE, 25 * MM, 5 * MM)
    rf = simulate(PROBE, np.array([0.0]), np.array([20 * MM]), np.array([1.0]), 0.0, t0, n)
    env = np.abs(analytic(rf))
    centre = PROBE.n_elements // 2
    t_peak = t0 + np.argmax(env[centre]) / PROBE.fs
    expected = (20 * MM + math.hypot(PROBE.x_elements[centre], 20 * MM)) / PROBE.c
    assert abs(t_peak - expected) < 1.5 / PROBE.fs


def test_pulse_has_the_requested_centre_frequency() -> None:
    _, p = pulse(PROBE, 400e6)
    spec = np.abs(np.fft.rfft(p, 1 << 16))
    f = np.fft.rfftfreq(1 << 16, 1 / 400e6)
    assert abs(f[np.argmax(spec)] - PROBE.fc) < 0.05 * PROBE.fc


@pytest.mark.parametrize("theta_deg", [0.0, 12.0])
def test_das_focuses_a_point_where_it_is(theta_deg: float) -> None:
    t0, n = time_axis(PROBE, 30 * MM, 10 * MM)
    th = math.radians(theta_deg)
    rf = simulate(PROBE, np.array([4 * MM]), np.array([22 * MM]), np.array([1.0]), th, t0, n)
    x = np.arange(2, 6, 0.05) * MM
    z = np.arange(20, 24, 0.05) * MM
    env = np.abs(das(analytic(rf), PROBE, th, t0, x, z, 1.75))
    iz, ix = np.unravel_index(int(np.argmax(env)), env.shape)
    assert abs(x[ix] - 4 * MM) <= 0.06 * MM and abs(z[iz] - 22 * MM) <= 0.06 * MM


def test_compounding_narrows_the_main_lobe() -> None:
    t0, n = time_axis(PROBE, 25 * MM, 5 * MM)
    x = np.arange(-2, 2, 0.02) * MM
    z = np.arange(19, 21, 0.02) * MM
    thetas = [math.radians(a) for a in (-12, -6, 0, 6, 12)]
    rfs = [
        simulate(PROBE, np.array([0.0]), np.array([20 * MM]), np.array([1.0]), t, t0, n)
        for t in thetas
    ]
    one = np.abs(compound(rfs[2:3], thetas[2:3], PROBE, t0, x, z, 1.75))
    five = np.abs(compound(rfs, thetas, PROBE, t0, x, z, 1.75))
    w1 = fwhm(one[np.argmax(one.max(axis=1))], 0.02)
    w5 = fwhm(five[np.argmax(five.max(axis=1))], 0.02)
    assert w5 < 0.8 * w1


def test_envelope_of_a_tone_burst_is_its_amplitude() -> None:
    t = np.arange(4000) / 40e6
    sig = 3.0 * np.cos(2 * np.pi * 5e6 * t)
    env = np.abs(analytic(sig[None]))[0]
    assert np.allclose(env[200:-200], 3.0, atol=0.01)  # away from the ends


def test_fwhm_of_a_gaussian() -> None:
    sigma = 0.3
    xs = np.arange(-3, 3, 0.01)
    prof = np.exp(-(xs**2) / (2 * sigma**2))
    assert fwhm(prof, 0.01) == pytest.approx(2 * math.sqrt(2 * math.log(2)) * sigma, rel=1e-3)
    assert math.isnan(fwhm(np.ones(10), 1.0))


def test_peak_sidelobe() -> None:
    xs = np.linspace(-5, 5, 2001)
    prof = np.abs(np.sinc(xs))  # first side lobe of sinc is -13.26 dB
    assert peak_sidelobe_db(prof) == pytest.approx(-13.26, abs=0.05)


def test_apodization_window() -> None:
    z = np.array([[17.5 * MM]])
    assert hann_apodization(np.array([[0.0]]), z, 0.0, 1.75)[0, 0] == 1.0  # centre: full weight
    assert hann_apodization(np.array([[6 * MM]]), z, 0.0, 1.75)[0, 0] == 0.0  # outside aperture


def test_cyst_metrics_on_ideal_image() -> None:
    rng = np.random.default_rng(0)
    x = np.arange(-10, 10, 0.1) * MM
    z = np.arange(0, 20, 0.1) * MM
    env = rng.rayleigh(1.0, (len(z), len(x)))
    zz, xx = np.meshgrid(z, x, indexing="ij")
    env[np.hypot(xx, zz - 10 * MM) < 3 * MM] = 0.0  # perfectly black cyst
    m = cyst_cnr(env, x, z, 0.0, 10 * MM, 3 * MM)
    # With a black inside, CNR equals the background mean/std: about 1.91 for Rayleigh.
    assert m["speckle_snr"] == pytest.approx(1.91, abs=0.1)
    assert m["cnr"] == pytest.approx(m["speckle_snr"], rel=1e-6)


def test_phantom_has_no_scatterers_in_cysts() -> None:
    rng = np.random.default_rng(1)
    sx, sz, _ = speckle_phantom(
        rng, (-5 * MM, 5 * MM), (0, 10 * MM), 50 / MM**2, [(0.0, 5 * MM, 2 * MM)]
    )
    assert np.all(np.hypot(sx, sz - 5 * MM) > 2 * MM)


def test_log_compress_range() -> None:
    db = log_compress(np.array([1.0, 0.1, 1e-9]), 60)
    assert db[0] == 0.0 and db[1] == pytest.approx(-20.0) and db[2] == -60.0


def test_run_beamforming_quick(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [
            sys.executable,
            str(repo / "scripts/run_beamforming.py"),
            "--out",
            str(tmp_path),
            "--quick",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res.returncode == 0, res.stderr[-2000:]
    report = (tmp_path / "beamforming.md").read_text(encoding="utf-8")
    assert "SIMULATED" in report and chr(0x2014) not in report
    assert (tmp_path / "figures/beamform_bmode.png").exists()
