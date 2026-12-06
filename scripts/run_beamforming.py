"""Phase 7: plane-wave delay-and-sum on SIMULATED channel data; 1 angle vs coherent compounding.

    python scripts/run_beamforming.py

Simulates two phantoms (src/sonoseg/beamform/simulate.py), beamforms every steering angle once,
then forms each compounded image by adding the complex single-angle images of its angles.
Measures lateral and axial FWHM on point targets and CNR on anechoic cysts.

Writes reports/beamforming.md, reports/beamforming/metrics.csv and
reports/figures/beamform_bmode.png, beamform_profiles.png.
"""

from __future__ import annotations

import argparse
import csv
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from sonoseg.beamform.das import analytic, das, log_compress
from sonoseg.beamform.metrics import cyst_cnr, fwhm, peak_sidelobe_db
from sonoseg.beamform.simulate import Probe, simulate, speckle_phantom, time_axis

REPO = Path(__file__).resolve().parents[1]
MM = 1e-3


def angle_sets(cfg: dict[str, Any]) -> dict[int, list[float]]:
    """Each set spreads its angles evenly over [-max, +max]; 1 angle means 0 degrees.

    With max 16 degrees, the 5- and 11-angle sets are subsets of the 21-angle set, so all
    single-angle images are computed once and reused.
    """
    amax = cfg["angle_max_deg"]
    return {
        n: [0.0] if n == 1 else [float(a) for a in np.linspace(-amax, amax, n)]
        for n in cfg["n_angles"]
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=REPO / "configs" / "beamform.yaml")
    ap.add_argument("--out", type=Path, default=REPO / "reports")
    ap.add_argument("--quick", action="store_true", help="coarse grid, for tests")
    args = ap.parse_args(argv)
    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    pc, bc, ph = cfg["probe"], cfg["beamform"], cfg["phantoms"]
    probe = Probe(
        pc["n_elements"],
        pc["pitch_mm"] * MM,
        pc["fc_mhz"] * 1e6,
        pc["bandwidth"],
        pc["fs_mhz"] * 1e6,
        pc["c"],
    )
    g = bc["grid_mm"]
    step = g["step"] * (4 if args.quick else 1)
    x = np.arange(g["x"][0], g["x"][1] + 1e-9, step) * MM
    z = np.arange(g["z"][0], g["z"][1] + 1e-9, step) * MM
    t_start, n_samples = time_axis(probe, z[-1], max(abs(x[0]), abs(x[-1])))
    sets = angle_sets(bc)
    all_angles = sorted({a for v in sets.values() for a in v})
    rng = np.random.default_rng(ph["seed"])

    # ---- phantoms
    pts = np.array(ph["resolution"]["points_mm"], float) * MM
    res_amp = np.ones(len(pts))
    cc = ph["contrast"]
    cysts = [(cx * MM, cz * MM, r * MM) for cx, cz, r in cc["cysts_mm"]]
    sx, sz, samp = speckle_phantom(
        rng,
        tuple(np.array(cc["x_mm"]) * MM),
        tuple(np.array(cc["z_mm"]) * MM),
        cc["density_per_mm2"] / MM**2,
        cysts,
    )

    # ---- simulate and beamform every angle once
    fine_step = bc["fine_step_mm"] * MM * (4 if args.quick else 1)
    half = bc["fine_half_mm"] * MM
    fine_axes = [
        (np.arange(px - half, px + half, fine_step), np.arange(pz - half, pz + half, fine_step))
        for px, pz in pts
    ]
    single_contrast, single_points = {}, {}
    t_das = []
    for a in all_angles:
        th = np.radians(a)
        rf_c = simulate(probe, sx, sz, samp, th, t_start, n_samples)
        rf_r = simulate(probe, pts[:, 0], pts[:, 1], res_amp, th, t_start, n_samples)
        t0 = time.perf_counter()
        single_contrast[a] = das(analytic(rf_c), probe, th, t_start, x, z, bc["f_number"])
        t_das.append(time.perf_counter() - t0)
        iq_r = analytic(rf_r)
        single_points[a] = [
            das(iq_r, probe, th, t_start, fx, fz, bc["f_number"]) for fx, fz in fine_axes
        ]
        print(f"  angle {a:+.1f} deg done", flush=True)

    # ---- compound and measure
    rows = []
    images: dict[int, np.ndarray] = {}
    res_images: dict[int, np.ndarray] = {}
    profiles: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for n, angs in sets.items():
        env = np.abs(sum(single_contrast[a] for a in angs))
        images[n] = env
        cyst_m = [cyst_cnr(env, x, z, *c) for c in cysts]
        point_m = []
        for k, ((px, pz), (fx, fz)) in enumerate(zip(pts, fine_axes, strict=True)):
            penv = np.abs(sum(single_points[a][k] for a in angs))
            iz, ix = np.unravel_index(int(np.argmax(penv)), penv.shape)
            point_m.append(
                {
                    "lateral": fwhm(penv[iz], fine_step / MM),
                    "axial": fwhm(penv[:, ix], fine_step / MM),
                    "psl": peak_sidelobe_db(penv[iz]),
                    "dx": (fx[ix] - px) / MM,
                    "dz": (fz[iz] - pz) / MM,
                }
            )
            if abs(px) < 1e-9 and abs(pz - 20 * MM) < 1e-9:
                profiles[n] = (fx / MM, penv[iz] / penv.max())
        rows.append(
            {
                "n_angles": n,
                **{f"lateral_fwhm_mm_p{k}": m["lateral"] for k, m in enumerate(point_m)},
                **{f"axial_fwhm_mm_p{k}": m["axial"] for k, m in enumerate(point_m)},
                **{f"lateral_psl_db_p{k}": m["psl"] for k, m in enumerate(point_m)},
                "lateral_fwhm_mean_mm": float(np.mean([m["lateral"] for m in point_m])),
                "lateral_psl_mean_db": float(np.mean([m["psl"] for m in point_m])),
                "axial_fwhm_mean_mm": float(np.mean([m["axial"] for m in point_m])),
                "max_position_error_mm": float(max(np.hypot(m["dx"], m["dz"]) for m in point_m)),
                **{f"cnr_cyst{k}": m["cnr"] for k, m in enumerate(cyst_m)},
                **{f"contrast_db_cyst{k}": m["contrast_db"] for k, m in enumerate(cyst_m)},
                **{f"speckle_snr_cyst{k}": m["speckle_snr"] for k, m in enumerate(cyst_m)},
                "das_seconds": float(np.mean(t_das)) * len(angs),
            }
        )
    # resolution phantom full images for the figure (only the sets shown)
    shown = [min(sets), max(sets)]
    for n in shown:
        acc = np.zeros((len(z), len(x)), complex)
        for a in sets[n]:
            th = np.radians(a)
            rf_r = simulate(probe, pts[:, 0], pts[:, 1], res_amp, th, t_start, n_samples)
            acc += das(analytic(rf_r), probe, th, t_start, x, z, bc["f_number"])
        res_images[n] = np.abs(acc)

    out = args.out / "beamforming"
    out.mkdir(parents=True, exist_ok=True)
    (args.out / "figures").mkdir(parents=True, exist_ok=True)
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})

    dr = bc["dynamic_range_db"]
    ext = [x[0] / MM, x[-1] / MM, z[-1] / MM, z[0] / MM]
    fig, axes = plt.subplots(2, len(shown), figsize=(4.5 * len(shown), 9), squeeze=False)
    for c, n in enumerate(shown):
        for row_i, (img, name) in enumerate(((res_images[n], "points"), (images[n], "cysts"))):
            ax = axes[row_i][c]
            ax.imshow(
                log_compress(img, dr), cmap="gray", extent=ext, vmin=-dr, vmax=0, aspect="equal"
            )
            ax.set_title(f"SIMULATED {name}, {n} angle{'s' if n > 1 else ''}", fontsize=9)
            ax.set_xlabel("x (mm)")
            ax.set_ylabel("depth z (mm)")
    fig.tight_layout()
    fig.savefig(args.out / "figures/beamform_bmode.png", dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    for n, (px, prof) in sorted(profiles.items()):
        ax.plot(px, 20 * np.log10(np.maximum(prof, 1e-6)), label=f"{n} angle{'s' if n > 1 else ''}")
    ax.axhline(-6, color="grey", ls="--", lw=0.8)
    ax.set_ylim(-60, 2)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("dB")
    ax.set_title("SIMULATED: lateral profile through the point at z = 20 mm")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "figures/beamform_profiles.png", dpi=110)
    plt.close(fig)
    report(args.out / "beamforming.md", cfg, rows, pts, cysts, sx, len(all_angles), args.quick)
    print(f"Wrote {args.out / 'beamforming.md'}")


def report(
    path: Path,
    cfg: dict[str, Any],
    rows: list[dict[str, Any]],
    pts: np.ndarray,
    cysts: list[tuple[float, float, float]],
    sx: np.ndarray,
    n_angles_total: int,
    quick: bool,
) -> None:
    pc, bc = cfg["probe"], cfg["beamform"]
    lines = [
        "# Phase 7: plane-wave beamforming (SIMULATED DATA)",
        "",
        "Generated by `scripts/run_beamforming.py`. Do not edit by hand: rerun the script.",
        "",
        "**All channel data in this report is simulated** by `src/sonoseg/beamform/simulate.py`.",
        "The PICMUS challenge data could not be downloaded from the environment used to build",
        "this project. The simulator models point scatterers and a Gaussian-modulated pulse only:",
        "no attenuation, no element directivity, no transducer impulse response, no noise, no",
        "multiple scattering. Results show how the method behaves, not real-scanner performance.",
        "",
        f"- Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} on {platform.system()},"
        f" Python {platform.python_version()}{' (QUICK coarse-grid run)' if quick else ''}",
        f"- Probe: {pc['n_elements']} elements, pitch {pc['pitch_mm']} mm, {pc['fc_mhz']} MHz, "
        f"{int(pc['bandwidth'] * 100)} % bandwidth, sampled at {pc['fs_mhz']} MHz, c = {pc['c']} m/s",
        f"- Plane waves steered over +/- {bc['angle_max_deg']} degrees; receive Hann apodization, "
        f"F-number {bc['f_number']}; {n_angles_total} distinct angles simulated",
        f"- Phantoms: {len(pts)} point targets (no background); speckle with {len(sx)} scatterers "
        f"and {len(cysts)} anechoic cysts of radius {cysts[0][2] / MM:.0f} mm",
        "",
        "## Results",
        "",
        "| angles | lateral FWHM mean (mm) | lateral peak side lobe mean (dB) | axial FWHM mean (mm) "
        "| max position error (mm) | CNR cyst 1 | CNR cyst 2 | contrast cyst 1 (dB) | "
        "contrast cyst 2 (dB) | DAS time (s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *[
            f"| {r['n_angles']} | {r['lateral_fwhm_mean_mm']:.3f} | {r['lateral_psl_mean_db']:.1f} | "
            f"{r['axial_fwhm_mean_mm']:.3f} | "
            f"{r['max_position_error_mm']:.3f} | {r['cnr_cyst0']:.2f} | {r['cnr_cyst1']:.2f} | "
            f"{r['contrast_db_cyst0']:.1f} | {r['contrast_db_cyst1']:.1f} | {r['das_seconds']:.1f} |"
            for r in rows
        ],
        "",
        "FWHM is the -6 dB width of the envelope through each point target, measured on a "
        f"{bc['fine_step_mm']} mm grid. Point positions (x, z mm): "
        + ", ".join(f"({p[0] / MM:.0f}, {p[1] / MM:.0f})" for p in pts)
        + ".",
        "Per-point values: `reports/beamforming/metrics.csv`.",
        "",
        "Peak side lobe: the highest lateral side lobe outside the main lobe (between the first",
        "minima), relative to the peak. FWHM alone can improve while side lobes get worse.",
        f"It is measured within +/- {bc['fine_half_mm']} mm of each point: the single-angle value",
        "looks good only because its main lobe is wide and its edge-wave artefacts (the X-shaped",
        "arcs in figures/beamform_bmode.png) lie outside that window.",
        "",
        "CNR = |mean inside - mean background| / sqrt(var inside + var background) on the envelope;",
        "inside is within 0.8 r of the cyst centre, background a ring from 1.2 r to 1.8 r.",
        "Contrast = 20 log10(mean inside / mean background).",
        "For an anechoic cyst, CNR cannot exceed mean / std of the background speckle (about 1.9):",
        "as the inside approaches zero, CNR approaches that ceiling. Coherent compounding keeps the",
        "speckle pattern, so CNR saturates while contrast keeps improving; contrast is the more",
        "informative measure of clutter here.",
        "",
        "Check that the background is fully developed speckle (mean / std of the envelope, about "
        "1.91 for Rayleigh): "
        + ", ".join(
            f"{r['n_angles']} angle(s): {r['speckle_snr_cyst0']:.2f} and {r['speckle_snr_cyst1']:.2f}"
            for r in rows
        )
        + ".",
        "",
        "DAS time: NumPy, single thread, whole grid, summed over the angles of each set.",
        "",
        "## Figures",
        "",
        f"- `figures/beamform_bmode.png`: B-mode images ({bc['dynamic_range_db']} dB dynamic range)"
        " with the fewest and most angles.",
        "- `figures/beamform_profiles.png`: lateral profile through the point at z = 20 mm.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
