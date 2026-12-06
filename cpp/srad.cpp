// SRAD in C++. Same formulas, precision (float32) and order of operations as the NumPy code,
// so the two can be compared pixel by pixel. See srad.py for the maths in words.

#include "srad.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace sonoseg {

namespace {
constexpr float kEps = 1e-3f;  // same floor as EPS in srad.py: keeps divisions by the pixel safe
}  // namespace

namespace {

// Coefficient c for one pixel from its value and its 4 neighbours. Inline so the compiler can
// vectorise the interior loop below. Same formulas and order as the NumPy code.
inline float coefficient(float c0, float vn, float vs, float vw, float ve, float q0f,
                         float denom_c) {
    const float dn = vn - c0;
    const float ds = vs - c0;
    const float dw = vw - c0;
    const float de = ve - c0;
    const float g2 = (dn * dn + ds * ds + dw * dw + de * de) / (c0 * c0);
    const float lap = (dn + ds + dw + de) / c0;
    const float num = 0.5f * g2 - (lap * lap) / 16.0f;
    const float t = 1.0f + 0.25f * lap;
    const float q_sq = num / (t * t);
    const float c = 1.0f / (1.0f + (q_sq - q0f) / denom_c);
    // inf or nan means "huge q", i.e. an edge: no smoothing (same as nan_to_num -> 0).
    // Written as a select, not an if, so it does not block vectorisation.
    const float finite = std::isfinite(c) ? c : 0.0f;
    return std::min(std::max(finite, 0.0f), 1.0f);
}

inline float update(float c0, float cc, float cs, float ce, float vn, float vs, float vw,
                    float ve, float step) {
    const float div = cc * (vn - c0) + cs * (vs - c0) + cc * (vw - c0) + ce * (ve - c0);
    return std::max(c0 + step * div, kEps);
}

}  // namespace

void srad_step(const float* in, float* out, float* coeff, std::size_t height, std::size_t width,
               double q0_sq, double lam) {
    // Constants computed once, in double and then cast to float, exactly as NumPy does when a
    // Python float meets a float32 array.
    const float q0f = static_cast<float>(q0_sq);
    const float denom_c = static_cast<float>(q0_sq * (1.0 + q0_sq));
    const float step = static_cast<float>(0.25 * lam);

    // Why rows are handled through pointers and the first/last column separately: in the
    // interior every neighbour exists, so the inner x loop has no branches and the compiler
    // can process several pixels per instruction (SIMD). Neighbours outside the image are the
    // nearest edge pixel (edge replication, like np.pad(mode="edge")).
    for (std::size_t y = 0; y < height; ++y) {
        const float* row = in + y * width;
        const float* up = in + (y == 0 ? 0 : y - 1) * width;
        const float* down = in + (y + 1 == height ? y : y + 1) * width;
        float* crow = coeff + y * width;
        if (width == 1) {
            crow[0] = coefficient(row[0], up[0], down[0], row[0], row[0], q0f, denom_c);
            continue;
        }
        crow[0] = coefficient(row[0], up[0], down[0], row[0], row[1], q0f, denom_c);
        for (std::size_t x = 1; x + 1 < width; ++x) {
            crow[x] = coefficient(row[x], up[x], down[x], row[x - 1], row[x + 1], q0f, denom_c);
        }
        const std::size_t l = width - 1;
        crow[l] = coefficient(row[l], up[l], down[l], row[l - 1], row[l], q0f, denom_c);
    }

    // Pass 2: flux update. North and west use this pixel's c, south and east the neighbour's,
    // so the flux between two pixels uses one coefficient seen from both sides.
    for (std::size_t y = 0; y < height; ++y) {
        const std::size_t ys = (y + 1 == height ? y : y + 1);
        const float* row = in + y * width;
        const float* up = in + (y == 0 ? 0 : y - 1) * width;
        const float* down = in + ys * width;
        const float* crow = coeff + y * width;
        const float* cdown = coeff + ys * width;
        float* orow = out + y * width;
        if (width == 1) {
            orow[0] = update(row[0], crow[0], cdown[0], crow[0], up[0], down[0], row[0], row[0], step);
            continue;
        }
        orow[0] = update(row[0], crow[0], cdown[0], crow[1], up[0], down[0], row[0], row[1], step);
        for (std::size_t x = 1; x + 1 < width; ++x) {
            orow[x] = update(row[x], crow[x], cdown[x], crow[x + 1], up[x], down[x], row[x - 1],
                             row[x + 1], step);
        }
        const std::size_t l = width - 1;
        orow[l] = update(row[l], crow[l], cdown[l], crow[l], up[l], down[l], row[l - 1], row[l], step);
    }
}

void srad_iterations(float* image, std::size_t height, std::size_t width, double q0,
                     int iterations, double lam, double rho) {
    // RAII: the two work buffers free themselves when this function returns, even on error.
    std::vector<float> coeff(height * width);
    std::vector<float> next(height * width);
    std::vector<float> cur(image, image + height * width);
    const double dt = 0.25 * lam;
    for (int k = 0; k < iterations; ++k) {
        const double q0_t = q0 * std::exp(-rho * k * dt);
        srad_step(cur.data(), next.data(), coeff.data(), height, width, q0_t * q0_t, lam);
        std::swap(cur, next);  // swaps the internal pointers only: no copying of pixels
    }
    std::copy(cur.begin(), cur.end(), image);
}

}  // namespace sonoseg
