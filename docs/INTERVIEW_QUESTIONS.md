# Interview questions with model answers

Ten questions an interviewer for an ultrasound imaging role could ask about this project.
The answers are short on purpose: say them in your own words, then go deeper if asked.
Numbers come from the reports named in brackets.

## 1. What is speckle, and why is it not ordinary noise?

Speckle is the granular texture in ultrasound images. Each resolution cell holds many
scatterers far smaller than the wavelength, and their echoes add with random phases. The sum
is a random walk in the complex plane, so the envelope follows a Rayleigh distribution when
there are many scatterers. It is deterministic (the same probe position gives the same
pattern), it is multiplicative (it scales with local echo strength), and its grain size is
set by the system's point spread function, not by the tissue. That is why a filter designed
for additive white noise does the wrong thing on it.

## 2. How did you check that your simulated speckle was realistic?

For fully developed speckle the envelope's mean divided by its standard deviation is about
1.91. My first simulation gave 1.6, which meant too few scatterers per resolution cell
(about 4). Raising the density to 50 per mm², about 12 per cell, brought thin depth bands
to 1.8 to 1.9. I fixed this before comparing any beamforming settings. [beamforming.md,
docs/notes/phase7_beamforming.md]

## 3. Why does SRAD work differently from a bilateral filter?

SRAD (Yu and Acton) is anisotropic diffusion whose diffusion coefficient comes from the
instantaneous coefficient of variation, compared with the coefficient of variation expected
for pure speckle. Where local statistics look like speckle it smooths; where they look like
an edge it stops. It is built on the multiplicative speckle model. A bilateral filter
weights neighbours by distance and intensity difference and assumes nothing about speckle.
On BUSI, SRAD gave the largest CNR gain (0.059) at the lowest border sharpness (0.922),
bilateral slightly less of both. [filters.md]

## 4. Your filters improved image quality but not segmentation. Is the study just underpowered?

No, and that is why the plan defined the outcome in advance. With 631 lesion images and
paired comparisons, the study could detect a difference of about 0.010 to 0.017 Dice at 80 %
power. All three 95 % confidence intervals lie inside ±0.02, the smallest effect I had said
would matter. So the result is "no meaningful change", not "inconclusive". The likely reason
is that a U-Net learns its own smoothing, and BUSI images are already log-compressed and
post-processed by the scanner. [study.md]

## 5. Why did you resample clusters instead of images in the bootstrap?

Near-duplicate images are not independent: if one is hard, its copy is hard too. Resampling
single images would treat 631 images as 631 independent samples and make the confidence
intervals too narrow. BUSI has no patient IDs, so I used the 495 near-duplicate clusters as
the unit, both for the bootstrap and for the sign-flip permutation test. [study.md]

## 6. How did you find and handle data leakage?

I computed a perceptual hash for every image and linked pairs within Hamming distance 10,
then joined pairs into clusters with union-find. 42.9 % of images have a near-copy. A random
5-fold split puts on average 182.5 of 226 pairs across training and test. I used
StratifiedGroupKFold so each cluster stays in one fold, which gives zero cross-fold pairs,
and I excluded 18 images whose duplicates had a different class label. I also said openly
that the threshold of 10 was chosen after looking at the data. [data_audit.md]

## 7. Why was INT8 not faster than fp32 on the CPU?

Static quantization inserts quantize and dequantize steps around each quantized operator.
In this U-Net, instance normalisation stays in float32, so the graph keeps converting
between int8 and float32, and that overhead cancels the faster integer convolutions. The
model file shrank from 6.75 to 1.94 MB, latency went from 12.41 to 13.34 ms, and mean Dice
dropped by 0.004. Before deploying INT8 I would also check worst-case images: one changed
by 0.374 Dice. [inference.md]

## 8. How did you make the C++ SRAD bit-identical to NumPy, and why is it faster?

Both versions use float32, the same formulas in the same order, the same edge replication
and the same initial speckle estimate. I disabled fused multiply-add in the build
(`-ffp-contract=off` on GCC, `/fp:precise` on MSVC), because FMA rounds once instead of
twice and would change the last bits. It is faster because NumPy makes about 20 passes over
the image per iteration with temporary arrays, while the C++ loop makes 2 passes and
allocates once. Moving the border handling out of the inner loop let the compiler use SIMD,
which took it from about 2× to 6×. [srad_cpp.md]

## 9. What does pybind11 do in your extension, and what about the GIL?

The signature `py::array_t<float, c_style | forcecast>` means a C-contiguous float32 NumPy
array reaches C++ as NumPy's own memory with no copy, and anything else is converted once.
The binding allocates the output as a new NumPy array, copies the input into it and filters
it in place, so Python receives the result without another copy. Working buffers are
`std::vector`s, freed automatically (RAII). The loop touches no Python objects, so it
releases the GIL (`py::gil_scoped_release`) and other Python threads can run, for example
reading the next frame. A test checks the output against the NumPy version.
[cpp/bindings.cpp, tests/test_srad_cpp.py]

## 10. In plane-wave imaging, why compound several angles, and what is the trade-off?

A single plane wave has no transmit focus, so lateral resolution and contrast are poor.
Steering several plane waves and summing the beamformed images coherently synthesises a
transmit focus everywhere. In my simulation, 21 angles narrowed lateral width from 1.10 to
0.57 mm and darkened cysts by 8 to 11 dB. The cost is frame rate, since each angle is one
transmit, and motion between transmits breaks coherence. Five angles gave the narrowest main
lobe but side lobes 8 dB higher than 21 angles, so FWHM alone is not enough to choose the
angle count. Cyst CNR barely moved because it is capped near the speckle mean/std of about
1.9; contrast in dB showed the improvement better. All of this is simulated data.
[beamforming.md]
