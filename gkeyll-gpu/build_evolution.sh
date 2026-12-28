#!/usr/bin/env bash
# Disposable kit after build_diffusion.sh (optionally also build_replay.sh).
set -euo pipefail
pilot=$(cd "$(dirname "$0")" && pwd)
source ./env.sh
cd "$d"
tip=6362e2a19fa5
test -f "$tip/linked"
(cd "$tip" && sha256sum -c SHA256SUMS)
export CPATH="$pilot:$d/nvtx/include"
cd "$tip/code"
test -f ../diffusion/SHA256SUMS
python3 -B "$pilot/evolve.py" "$d/bounded.c" "$@"
inc=$(find {core,moments,vlasov,gyrokinetic}/ker -type d -printf ' -I%p')
nvcc -c -O3 -g --forward-unknown-to-host-compiler --use_fast_math -ffast-math -fPIC -march=x86-64 \
  -DGKYL_HAVE_MOMENTS -DGKYL_HAVE_VLASOV -DGKYL_HAVE_GYROKINETIC -DGKYL_HAVE_CUDSS \
  -DGIT_COMMIT_ID="\"$tip\"" -I"$d/cuda/include" -I"$d/deps/superlu/include" -I"$d/deps/blas/include" \
  -Icore/minus -Icore/minus/STC/include -I{core,moments,vlasov,gyrokinetic}/{zero,apps} \
  -Igyrokinetic/{creg,data/adas} $inc -I"$pilot" evolution.c -o ../evolution.o
make -s -j"${JOBS:-10}" gyrokinetic GIT_TIP="$tip" > ../evolution-build.log 2>&1
mkdir ../evolution
cp cuda-build/gyrokinetic/libg0gyrokinetic.so ../evolution/
cd ../evolution
strip --strip-debug libg0gyrokinetic.so
export LD_LIBRARY_PATH=$PWD:$LD_LIBRARY_PATH
gcc -O3 -o bench ../evolution.o -L. -lg0gyrokinetic -lcudart -lm -lpthread -ldl
ldd -r ./bench > links.log
if grep -E 'not found|undefined symbol' links.log; then exit 5; fi
./bench -h >usage.log 2>&1 || test "$?" -eq 255
grep -q 'Usage:' usage.log
cuobjdump -lelf libg0gyrokinetic.so > gpu-code.txt
grep -q sm_90 gpu-code.txt
nm -D libg0gyrokinetic.so > symbols.txt
for k in miller_begin miller_report miller_diffusion_replay miller_audit; do
  grep -q " T $k$" symbols.txt
done
sha256sum libg0gyrokinetic.so bench > SHA256SUMS
touch ready
