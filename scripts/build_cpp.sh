#!/bin/bash
# Build the DTVO C++ core (src/cpp) into src/dtvo/_core*.so, with the conda 312ml Python.
#   scripts/build_cpp.sh               optimised for this CPU
#   DTVO_ARCH=x86-64-v3 scripts/build_cpp.sh   portable to any AVX2 CPU
set -e
cd "$(dirname "$0")/.."
PY=$(conda run -n 312ml python -c "import sys; print(sys.executable)" | tail -1)
PB=$(conda run -n 312ml python -m pybind11 --cmakedir | tail -1)
cmake -S src/cpp -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PY" \
      -Dpybind11_DIR="$PB" -DDTVO_ARCH="${DTVO_ARCH:-native}" > /dev/null
cmake --build build/cpp
