// SRAD (speckle-reducing anisotropic diffusion), C++17 port of the NumPy version in
// src/sonoseg/filters/srad.py. Kept free of Python types so it can be tested and reused alone.
#pragma once

#include <cstddef>

namespace sonoseg {

// Runs `iterations` SRAD steps in place on a row-major (C order) float32 image of shape
// (height, width). `q0` is the initial speckle coefficient of variation (estimated in Python,
// so both versions start from exactly the same value).
void srad_iterations(float* image, std::size_t height, std::size_t width, double q0,
                     int iterations, double lam, double rho);

// One step, exposed for tests: reads `in`, writes `out` (different buffers).
void srad_step(const float* in, float* out, float* coeff, std::size_t height, std::size_t width,
               double q0_sq, double lam);

}  // namespace sonoseg
