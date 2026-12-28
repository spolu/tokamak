#!/usr/bin/env bash
# Offline only. Use a disposable build tree immediately after build.sh.
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
source ./env.sh
tip=6362e2a19fa5
cd "$d/$tip/code"
test -f ../pilot/ready
(cd ../pilot && sha256sum -c SHA256SUMS)
cu=gyrokinetic/zero/dg_lbo_gyrokinetic_diff_cu.cu
priv=gyrokinetic/zero/gkyl_dg_lbo_gyrokinetic_diff_priv.h
printf '%s  %s\n' \
  5e066866494824536afbb8108078d7763fbdefedf745348832122b16091fa971 "$cu" \
  2f9c92e4fd7a4dc0aac74d0272c5640dbd7898f8c44da585af88d9c11defa3cd "$priv" | sha256sum -c -
mkdir ../diffusion
inc=$(find {core,moments,vlasov,gyrokinetic}/ker -type d -printf ' -I%p')
# Compare the host version of the new cell update with the original generic
# update in the already linked pilot. No driver, checkpoint or GPU needed.
g++ -std=gnu++17 -O2 -ffp-contract=off -I"$d/cuda/include" -I"$d/deps/superlu/include" \
  -I"$d/deps/blas/include" -Icore/minus -Icore/minus/STC/include \
  -I{core,moments,vlasov,gyrokinetic}/{zero,apps} -Igyrokinetic/{creg,data/adas} $inc \
  "$kit/test_diffusion.cc" -L../pilot -lg0gyrokinetic -lcudart -lm -o ../diffusion/compare
LD_LIBRARY_PATH="$PWD/../pilot:$LD_LIBRARY_PATH" ../diffusion/compare
# Append to the pinned TU for access to private types and device functions.
# Leave the pilot archive and runtime selection unchanged.
export CPATH="$kit:$d/nvtx/include"
printf '\n#include "diffusion.cuh"\n' >> "$cu"
make -s -j"${JOBS:-4}" gyrokinetic GIT_TIP="$tip" > ../diffusion/build.log 2>&1
cp cuda-build/gyrokinetic/libg0gyrokinetic.so ../diffusion/
cd ../diffusion
lib=libg0gyrokinetic.so
nm -D "$lib" > symbols.txt
grep ' T miller_diffusion_replay$' symbols.txt
cuobjdump -lelf "$lib" > gpu-code.txt
grep -q sm_90 gpu-code.txt
cuobjdump --dump-resource-usage "$lib" > resources.txt
grep -A1 -E 'mapped_diffusion|gkyl_hyper_dg_advance_cu_kernel' resources.txt
sha256sum "$lib" > SHA256SUMS
