#!/usr/bin/env bash
# Run inside the disposable Linux/x86-64 E3 build directory AFTER the stock build.
set -euo pipefail
pilot=$(cd "$(dirname "$0")" && pwd)
source ./env.sh
cd "$d"
tip=6362e2a19fa5
test -f "$tip/linked"
(cd "$tip" && sha256sum -c SHA256SUMS)
export CPATH="$d/nvtx/include"
cd "$tip/code"
python3 "$pilot/instrument.py" . --deck "$d/bounded.c"
inc=$(find {core,moments,vlasov,gyrokinetic}/ker -type d -printf ' -I%p')
nvcc -c -O3 -g --forward-unknown-to-host-compiler --use_fast_math -ffast-math -fPIC -march=x86-64 \
  -DGKYL_HAVE_MOMENTS -DGKYL_HAVE_VLASOV -DGKYL_HAVE_GYROKINETIC -DGKYL_HAVE_CUDSS \
  -DGIT_COMMIT_ID="\"$tip\"" -I"$d/cuda/include" -I"$d/deps/superlu/include" -I"$d/deps/blas/include" \
  -Icore/minus -Icore/minus/STC/include -I{core,moments,vlasov,gyrokinetic}/{zero,apps} \
  -Igyrokinetic/{creg,data/adas} $inc -I"$pilot" pilot.c -o ../pilot.o
make -s -j"${JOBS:-10}" gyrokinetic GIT_TIP="$tip" > ../rebuild.log 2>&1
mkdir ../pilot
cp cuda-build/gyrokinetic/libg0gyrokinetic.so ../pilot/
cd ../pilot
strip --strip-debug libg0gyrokinetic.so
export LD_LIBRARY_PATH=$PWD:$LD_LIBRARY_PATH
gcc -O3 -o bench ../pilot.o -L. -lg0gyrokinetic -lcudart -lm -lpthread -ldl
ldd -r ./bench > links.log
if grep -E 'not found|undefined symbol' links.log; then exit 5; fi
./bench -h >usage.log 2>&1 || test "$?" -eq 255
grep -q 'Usage:' usage.log
cuobjdump -lelf libg0gyrokinetic.so > gpu-code.txt
grep -q sm_90 gpu-code.txt
sha256sum libg0gyrokinetic.so bench > SHA256SUMS
touch ready
