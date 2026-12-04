# Phase 2 notes: speckle filters and contrast enhancement

1. Additive noise adds a fixed amount of error everywhere. Speckle is multiplicative,
   I = R x n: its fluctuation scales with brightness, and what stays constant is the
   coefficient of variation (std / mean).
2. So a speckle filter should decide "edge or speckle?" from local std relative to local mean.
   A fixed grey-level threshold (bilateral, Perona-Malik) over-smooths dark tissue or
   under-smooths bright tissue.
3. Perona-Malik anisotropic diffusion: heat-like smoothing whose conductance drops where the
   gradient is large, so edges survive. Its edge test uses the raw gradient: built for
   additive noise.
4. SRAD (Yu and Acton 2002) uses q, an instantaneous coefficient of variation built from the
   gradient and Laplacian divided by the pixel value. q close to the speckle level q0 means
   smooth fully; q much larger means an edge, so stop. q0 decays over iterations.
5. Non-local means averages pixels whose surrounding patches look alike, anywhere nearby.
6. CLAHE equalises the histogram tile by tile; the clip limit caps any bin before
   equalising, so flat regions do not get their speckle stretched to full contrast.
7. Caveat: BUSI PNGs are log-compressed, which makes speckle roughly additive, so SRAD's
   advantage may shrink. We measure rather than assume.

## Design choices

| Choice | Why | Alternative |
|---|---|---|
| uint8 in, uint8 out for every filter | the U-Net sees exactly what was measured | float pipelines: hidden rounding differences |
| SRAD q0 = median local CV (5x5) | no hand-drawn ROI possible for 762 images; median is robust to edges | ROI per image (paper); fixed q0 |
| NLM sigma from MAD of image minus 5x5 median | skimage estimate_sigma assumes white noise and underestimated correlated speckle about 20x on synthetic data, so NLM did nothing | estimate_sigma; fixed h |
| background patch chosen on the raw image, reused for all filters | otherwise each filter could pick its own smoothest region | per-filter patch |
| border sharpness = near step / far step | speckle makes raw gradients large, so a gradient-based score would punish filters for removing speckle | gradient magnitude at the border; Pratt's FOM (needs an edge map) |
| CNR ring 5 to 20 px outside the mask | hand-drawn borders are a few pixels off | ring touching the border |
| cluster bootstrap for the CNR gain CI | copies of one scan are not independent | image bootstrap: too narrow |
