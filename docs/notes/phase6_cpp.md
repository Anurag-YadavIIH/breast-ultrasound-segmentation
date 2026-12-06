# Phase 6 notes: SRAD in C++

1. NumPy SRAD is slow because each of 50 iterations makes about 20 full passes over memory and
   allocates temporaries. C++ makes 2 passes per iteration with neighbours in cache.
2. A NumPy (H, W) array is one row-major block: pixel (y, x) at y * W + x. Loop y outside, x
   inside to walk memory in order.
3. pybind11 `py::array_t<float, c_style | forcecast>` passes NumPy memory without a copy when
   the array is already C-contiguous float32; otherwise it converts once.
4. The output is allocated as a NumPy array in C++ and returned without a copy.
5. RAII: std::vector buffers free themselves at scope exit, even on exceptions. No new/delete.
6. The GIL is released during the loop because it touches no Python objects.
7. Matching NumPy: float32 everywhere, same formula order, same edge replication, same q0,
   constants computed in double then cast (as NumPy does), FMA contraction disabled.

## What happened while building it

- First version: correct (bit-identical) but only 2.1x faster. Bounds checks inside the pixel
  loop (is this the first or last row or column?) blocked vectorisation.
- Second version: first and last columns handled outside the inner loop, the per-pixel maths
  in inline functions, `isfinite` as a select instead of an if. Still bit-identical, about
  5x faster on the Linux test machine.

## Design choices

| Choice | Why | Alternative |
|---|---|---|
| q0 estimated in NumPy, passed to C++ | both versions start from the same value; box filter not re-implemented | port cv2.boxFilter border rules to C++ |
| `-ffp-contract=off`, `/fp:precise`, no fast-math | fused multiply-add rounds differently; fast-math breaks isfinite | faster but non-matching floats |
| branch-free interior loop | lets the compiler use SIMD | clamped indices for every pixel (2x slower) |
| NumPy stays the default backend | Phases 2 and 3 results stay exactly reproducible | switch default to C++ |
| scikit-build-core + CMake | `pip install -e .` builds it; same on Windows and Linux CI | setup.py with setuptools |
