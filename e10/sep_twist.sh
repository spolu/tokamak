#!/bin/bash
# macOS: build the standalone CPU DG boundary test, not the full solver.
set -euo pipefail
umask 077
src=$(cd "$1" && pwd)
dst="$2"
driver=$(cd "$(dirname "$0")" && pwd)/sep_twist.c
test ! -e "$dst"
mkdir "$dst"
cd "$dst"
inc=()
for d in core/{zero,minus,minus/STC/include,ker/basis} gyrokinetic/{zero,ker/twistshift}; do
  inc+=("-I$src/$d")
done
files=(core/zero/{alloc,array,array_ops,basis,cart_modal_gkhybrid,cart_modal_serendip,eval_on_nodes,gauss_quad_data,mat,math,range,rect_decomp,rect_grid,util}.c core/minus/pcg_basic.c gyrokinetic/zero/bc_twistshift.c)
for f in "${files[@]/#/$src/}" "$src"/core/ker/basis/*{ser,gkhyb}.c "$src"/gyrokinetic/ker/twistshift/*.c "$driver"; do
  cc -std=gnu11 -O0 -DGKYL_USING_FRAMEWORK_ACCELERATE -Wno-deprecated-declarations "${inc[@]}" -c "$f"
done
cc -Wl,-dead_strip -o twist ./*.o -framework Accelerate
