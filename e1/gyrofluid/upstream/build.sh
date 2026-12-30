#!/bin/bash
# Non-root CPU builds; each source and build directory is local to this job.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=$PWD
jobs=${JOBS:-3}
clone() {
    local dir=$1 repo=$2 tag=$3 rev=$4
    if ! test -d "$dir"; then
        git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$tag" "https://github.com/$repo.git" "$dir"
    fi
    test "$(git -C "$dir" rev-parse HEAD)" = "$rev"
    git -C "$dir" diff --exit-code HEAD --quiet
    echo "$dir $rev"
}
case "$1" in
    feltor)
        clone feltor feltor-dev/feltor v8.3.1 2aec34b39722ce6ae8c8b363981ae1ad4cb95589
        cd feltor
        cmake --preset cpu -DFELTOR_WITH_GLFW=OFF -DFELTOR_BUILD_TESTS=OFF \
            -DFELTOR_BUILD_BENCHMARKS=OFF -DCPM_USE_LOCAL_PACKAGES=ON \
            -DCMAKE_CXX_FLAGS="-O2 -march=native -g0" -DCMAKE_COMPILE_WARNING_AS_ERROR=OFF
        cmake --build build/cpu --target thermal_thermal feltor_feltor --parallel "$jobs"
        ;;
    gem)
        clone bout boutproject/BOUT-dev v5.2.0 650bfc6d0b952dc567fca625b2721b7ee543a608
        cd bout
        cmake -S . -B build -DBOUT_ENABLE_PYTHON=OFF -DBOUT_TESTS=OFF \
            -DBOUT_ENABLE_WARNINGS=OFF -DBOUT_USE_SUNDIALS=OFF -DBOUT_USE_FFTW=ON \
            -DBOUT_ENABLE_MPI=ON -DBOUT_BUILD_EXAMPLES=ON -DCMAKE_BUILD_TYPE=Release
        cmake --build build --target gyro-gem --parallel "$jobs"
        ;;
    *) exit 2 ;;
esac
find "$base" -type f \( -name thermal -o -name feltor -o -name gyro-gem \) -executable -exec sha256sum {} +
