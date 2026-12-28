#!/usr/bin/env bash
# Disposable tree only, after build_diffusion.sh. This library is for operator timing, not evolution timings.
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
source ./env.sh
tip=6362e2a19fa5
cd "$d/$tip/code"
(cd ../diffusion && sha256sum -c SHA256SUMS)
export CPATH="$kit:$d/nvtx/include"
python3 -B - "$kit" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from instrument import LBO,PINS,once
from hashlib import sha256
p = Path(LBO)
s = p.read_text()
old = s.removeprefix("#include <nvtx3/nvToolsExt.h>\n")
for part in ("drag", "diff"):
    old = once(old, f'  nvtxRangePushA("LBO {part}");\n', '').replace('  nvtxRangePop();\n', '', 1)
if sha256(old.encode()).hexdigest() != PINS[LBO]:
    raise ValueError("unexpected pilot updater")
s = once(s, '#include <gkyl_util.h>', '#include <gkyl_util.h>\n#include "replay.h"')
point = '  nvtxRangePushA("LBO diff");'
p.write_text(once(s, point, '  screen_diffusion(lbo, update_rng, fIn, cflrate, rhs);\n' + point))
PY
mkdir ../replay
make -s -j"${JOBS:-4}" gyrokinetic GIT_TIP="$tip" > ../replay/build.log 2>&1
cp cuda-build/gyrokinetic/libg0gyrokinetic.so ../pilot/bench ../replay/
cd ../replay
strip --strip-debug libg0gyrokinetic.so
export LD_LIBRARY_PATH=$PWD:$LD_LIBRARY_PATH
ldd -r ./bench > links.log
if grep -E 'not found|undefined symbol' links.log; then exit 5; fi
./bench -h >usage.log 2>&1 || test "$?" -eq 255
grep -q 'Usage:' usage.log
cuobjdump -lelf libg0gyrokinetic.so > gpu-code.txt
grep -q sm_90 gpu-code.txt
sha256sum libg0gyrokinetic.so bench > SHA256SUMS
