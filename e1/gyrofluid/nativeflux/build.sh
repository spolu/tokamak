#!/bin/bash
# Compile the C observer, not the Gkeyll GPU library. Supply only verified SM90
# binaries and matching headers, dependencies and generated sources.
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
source_tree=$(cd "$1" && pwd)
generated=$(cd "$2" && pwd)
deps=$(cd "$3" && pwd)
library=$(cd "$4" && pwd)
out=$(cd "$5" && pwd)
cd "$source_tree"
includes=(-I"$deps/superlu/include" -I"$deps/blas/include" -Icore/minus -Icore/minus/STC/include
 -I{core,moments,vlasov,gyrokinetic}/{zero,apps} -Igyrokinetic/{creg,data/adas} -I"$generated" -I"$here")
while read -r dir; do includes+=("-I$dir"); done < <(find {core,moments,vlasov,gyrokinetic}/ker -type d |sort)
flags=(-march=x86-64 -O3 -fPIC -DGKYL_HAVE_MOMENTS -DGKYL_HAVE_VLASOV -DGKYL_HAVE_GYROKINETIC -DGKYL_HAVE_CUDSS '-DGIT_COMMIT_ID="75c25360e3de"' -Werror=implicit-function-declaration -Werror=incompatible-pointer-types)
if [[ ${6:-} == check ]]; then
    gcc "${includes[@]}" "${flags[@]}" -fopenmp -fno-fast-math "$here/check.c" -L"$library" -lg0gyrokinetic -lm -lpthread -ldl -o "$out/check"
    "$out/check"
    exit
fi
gcc "${includes[@]}" "${flags[@]}" -ffast-math -c "$generated/driver.c" -o "$out/driver.o"
gcc "${includes[@]}" "${flags[@]}" -fopenmp -fno-fast-math -c "$here/observe.c" -o "$out/observe.o"
gcc -fopenmp -o "$out/pilot" "$out/driver.o" "$out/observe.o" -L"$library" -lg0gyrokinetic -Wl,--allow-shlib-undefined -lm -lpthread -ldl
sha256sum "$out"/{pilot,driver.o,observe.o}
