#!/bin/bash
# Build the independent CPU evaluator on macOS, not a simulator.
set -euo pipefail
umask 077
src=$(cd "$1" && pwd)
dst="$2"
driver=$(cd "$(dirname "$0")" && pwd)/c8_x0_native.c
test ! -e "$dst"
mkdir "$dst"
cd "$dst"
moment=gyrokinetic/ker/gyrokinetic_mom
basis=core/ker/basis
test "$(shasum -a 256 "$src/$moment/gyrokinetic_mom_3x2v_ser_p1.c" | cut -d' ' -f1)" = ee3367070cfc0bbe80e8cbdf630cb60b0d3f8e10adaedbac243ab595ead4611d
test "$(shasum -a 256 "$src/$basis/basis_eval_gkhyb.c" | cut -d' ' -f1)" = 2a0538846a7f9da7e5785f5b8667af7d003e491dad5d85af077b08ca843cdea2
inc=()
for d in core/{zero,minus,minus/STC/include} "$basis" "$moment"; do inc+=("-I$src/$d"); done
cc -std=gnu11 -O3 -ffp-contract=off -DGKYL_USING_FRAMEWORK_ACCELERATE -Wno-deprecated-declarations \
  "${inc[@]}" -dynamiclib "$src/$basis/basis_eval_gkhyb.c" \
  "$src/$moment/gyrokinetic_mom_3x2v_ser_p1.c" "$driver" -o native.dylib
