# Builds the C++ SRAD extension sonoseg._srad_cpp. Driven by scikit-build-core, so
# `pip install -e .` runs this automatically (see pyproject.toml).
cmake_minimum_required(VERSION 3.18)
project(sonoseg_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_srad_cpp srad.cpp bindings.cpp)

# Why these flags: optimise fully, but keep IEEE float semantics so results match NumPy.
# -ffp-contract=off / /fp:precise stop the compiler fusing a*b+c into one rounding step
# (FMA), which would make tiny differences from NumPy. No fast-math: it breaks isfinite().
if(MSVC)
  target_compile_options(_srad_cpp PRIVATE /O2 /fp:precise /W4)
else()
  target_compile_options(_srad_cpp PRIVATE -O3 -ffp-contract=off -Wall -Wextra)
endif()

install(TARGETS _srad_cpp DESTINATION sonoseg)
