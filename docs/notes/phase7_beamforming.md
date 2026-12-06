# Phase 7 notes: plane-wave beamforming

1. Plane wave: all elements fire together, one flat wave (optionally steered by theta) covers
   the whole image; every element records the echoes (channel data).
2. Delay for pixel (x, z) and element x_e: tau = (z cos theta + x sin theta)/c + sqrt((x-x_e)^2 + z^2)/c.
3. Delay-and-sum: read each element at its delay, add. Echoes from the pixel add in phase;
   others cancel. Software focusing for every pixel.
4. Apodization (Hann) lowers side lobes, widens the main lobe slightly. Constant F-number:
   aperture = depth / F#, so resolution stays similar with depth.
5. Envelope = magnitude of the analytic signal (Hilbert). Log compression to a dynamic range.
6. Coherent compounding: add complex images of several angles before the envelope. It
   synthesises a transmit focus: narrower main lobe, lower clutter.
7. FWHM (-6 dB width) measures the main lobe only; also check side lobes.
8. CNR of an anechoic cyst cannot exceed the background speckle mean/std (about 1.91), so it
   saturates; contrast in dB keeps showing improvement.

## What happened while building it

- Speckle check: background mean/std came out 1.6, not 1.91. Not the cyst ring (a pure speckle
  box gave the same). Cause 1: only about 4 scatterers per resolution cell; raised density from
  15 to 50 per mm^2 (about 12 per cell). Cause 2: brightness rises with depth (aperture grows,
  no attenuation), so tall regions mix different means. Both found before the angle comparison.
- 5 angles gave the narrowest main lobe but the highest side lobes (sparse angles); added a
  peak side-lobe metric so the report shows the trade-off instead of only FWHM.

## Design choices

| Choice | Why | Alternative |
|---|---|---|
| own simulator, labelled SIMULATED everywhere | PICMUS unreachable from the build environment | Field II (MATLAB), k-Wave (heavy) |
| impulses on a 4x finer time grid + one FFT convolution per element | fast and accurate fractional delays | add a pulse per scatterer (slow) |
| Hilbert before DAS, complex linear interpolation | keeps phase between samples; coherent compounding | interpolate RF, envelope at the end per angle |
| each angle beamformed once, sets formed by summing | 5- and 11-angle sets are subsets of the 21-angle set | beamform every set from scratch |
| fine 0.02 mm grid around points for FWHM | widths of 0.2 to 1 mm need sub-pixel accuracy | 0.1 mm image grid |
| peak side-lobe level alongside FWHM | sparse compounding narrows the main lobe but raises side lobes | FWHM only |
