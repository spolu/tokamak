#!/bin/bash
# Cross-build on x86-64 Ubuntu 24.04. input/deps.bin: BLAS, LAPACKE and SuperLU.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
d="$PWD"
: "${OUT:?}"
test "$(id -u)" -ne 0
test "$(df -B1 --output=avail .|tail -1)" -gt 30000000000
test "$(uname -m)" = x86_64
mkdir code cuda tmp "$OUT"/{base,seam}
export HOME="$d" TMPDIR="$d/tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LIBRARY_PATH=$d/deps/blas/lib:$d/deps/superlu/lib
export LD_LIBRARY_PATH=$LIBRARY_PATH
rev=75c25360e3de
echo "a25b5dc2b8a6ea596a9b7785d9f1173a02050df80f3548eadb3400202194afb5  input/source.bin" | sha256sum --check
tar -xzf input/source.bin --strip-components=1 -C code --no-same-owner
tar -xzf input/deps.bin --no-same-owner
python3 -B "$here/variant.py" driver input/deck.bin > pilot.c
compiler=gcc; dest=build; arch=(-march=x86-64); extra=()
case "$1" in
  cpu) ;;
  sm90)
    python3 -Bu "$here/redist.py" input/cuda.json
    test -e cuda/lib64 || ln -s lib cuda/lib64
    test -e cuda/include/cuDSS.h || ln -s cudss.h cuda/include/cuDSS.h
    export CUDA_HOME="$d/cuda" PATH="$d/cuda/bin:$PATH"
    export LIBRARY_PATH="$d/cuda/lib:$LIBRARY_PATH" LD_LIBRARY_PATH="$d/cuda/lib:$LD_LIBRARY_PATH"
    test -s cuda/lib/libcudss.so
    nvcc -V
    compiler=nvcc; dest=cuda-build
    arch=(-g --forward-unknown-to-host-compiler --use_fast_math -march=x86-64 -DGKYL_HAVE_CUDSS -I"$d/cuda/include")
    extra=(CUDA_ARCH=90 --use-cudss=yes --cudss-inc="$d/cuda/include" --cudss-lib="$d/cuda/lib" --cudamath-libdir="$d/cuda/lib")
    ;;
  *) exit 2;;
esac
cd code
./configure CC="$compiler" ARCH_FLAGS="-march=x86-64" --prefix="$d/deps" --app=gyrokinetic --lapack-inc="$d/deps/blas/include" --lapack-lib="-L$d/deps/blas/lib -llapacke -lopenblas" "${extra[@]}" >"$OUT/configure.log" 2>&1
inc=$(find {core,moments,vlasov,gyrokinetic}/ker -type d -printf ' -I%p')
"$compiler" -c -O3 "${arch[@]}" -ffast-math -fPIC -DGKYL_HAVE_MOMENTS -DGKYL_HAVE_VLASOV -DGKYL_HAVE_GYROKINETIC -DGIT_COMMIT_ID="\"$rev\"" -I"$d/deps/superlu/include" -I"$d/deps/blas/include" -Icore/minus -Icore/minus/STC/include -I{core,moments,vlasov,gyrokinetic}/{zero,apps} -Igyrokinetic/{creg,data/adas} $inc ../pilot.c -o ../pilot.o >"$OUT/deck.log" 2>&1 || { tail -14 "$OUT/deck.log";exit 1; }
for arm in base seam; do
  echo "building $arm $rev $1 $(date -u)"
  if test "$arm" = seam; then
    python3 -B "$here/variant.py" center .
  fi
  make -s -j7 gyrokinetic GIT_TIP="$rev" >"../$arm.log" 2>&1 || { tail -25 "../$arm.log"; exit 4; }
  tail -c 8192 "../$arm.log" >"$OUT/$arm/build.log"
  lib=libg0gyrokinetic.so
  cp "$dest/gyrokinetic/$lib" "$OUT/$arm/"
  strip --strip-debug "$OUT/$arm/$lib"
  if test "$arm" = base; then
    gcc -O3 -o "$OUT/pilot" ../pilot.o -L"$OUT/base" -lg0gyrokinetic -lm -lpthread -ldl
  else
    ! cmp -s "$OUT/base/$lib" "$OUT/seam/$lib" || exit 6
  fi
  (
    export LD_LIBRARY_PATH="$OUT/$arm:$LD_LIBRARY_PATH"
    ldd -r "$OUT/pilot" >"$OUT/$arm/link.log"
    if grep -E 'not found|undefined symbol' "$OUT/$arm/link.log";then exit 5;fi
    grep -Fq "$OUT/$arm/$lib" "$OUT/$arm/link.log"
    "$OUT/pilot" -h >"$OUT/$arm/usage.log" 2>&1 || test "$?" -eq 255
    grep -q 'Usage:' "$OUT/$arm/usage.log"
    if test "$1" = sm90;then
        cuobjdump -lelf "$OUT/$arm/$lib" >"../$arm.elf"
        grep -q 'sm_90' "../$arm.elf"
    fi
  )
done
cd "$OUT"
sha256sum pilot base/libg0gyrokinetic.so seam/libg0gyrokinetic.so > build.sha256
echo "linked $1 $(date -u)"
