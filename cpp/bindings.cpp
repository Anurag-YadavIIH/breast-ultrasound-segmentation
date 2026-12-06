// Python binding (pybind11): exposes srad_iterations and srad_step to Python as
// sonoseg._srad_cpp, taking and returning NumPy float32 arrays.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>

#include "srad.hpp"

namespace py = pybind11;

// c_style | forcecast: accept any NumPy array; if it is already C-contiguous float32, pybind11
// passes NumPy's own memory with no copy, otherwise it converts once.
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

namespace {

void check_2d(const FloatArray& a) {
    if (a.ndim() != 2) throw std::invalid_argument("expected a 2-D array");
    if (a.shape(0) < 1 || a.shape(1) < 1) throw std::invalid_argument("image is empty");
}

FloatArray iterations(const FloatArray& image, double q0, int iterations, double lam,
                      double rho) {
    check_2d(image);
    const auto h = static_cast<std::size_t>(image.shape(0));
    const auto w = static_cast<std::size_t>(image.shape(1));
    FloatArray out({image.shape(0), image.shape(1)});  // new NumPy array, returned without copy
    std::copy(image.data(), image.data() + h * w, out.mutable_data());
    {
        // Release the GIL: the loop touches no Python objects, so other threads may run.
        py::gil_scoped_release release;
        sonoseg::srad_iterations(out.mutable_data(), h, w, q0, iterations, lam, rho);
    }
    return out;
}

FloatArray step(const FloatArray& image, double q0_sq, double lam) {
    check_2d(image);
    const auto h = static_cast<std::size_t>(image.shape(0));
    const auto w = static_cast<std::size_t>(image.shape(1));
    FloatArray out({image.shape(0), image.shape(1)});
    std::vector<float> coeff(h * w);
    sonoseg::srad_step(image.data(), out.mutable_data(), coeff.data(), h, w, q0_sq, lam);
    return out;
}

}  // namespace

PYBIND11_MODULE(_srad_cpp, m) {
    m.doc() = "SRAD speckle filter in C++ (see cpp/srad.cpp)";
    m.def("srad_iterations", &iterations, py::arg("image"), py::arg("q0"),
          py::arg("iterations"), py::arg("lam"), py::arg("rho"),
          "Run SRAD iterations on a float32 image in [0, 1]; returns a new array.");
    m.def("srad_step", &step, py::arg("image"), py::arg("q0_sq"), py::arg("lam"),
          "One SRAD step (for tests).");
}
