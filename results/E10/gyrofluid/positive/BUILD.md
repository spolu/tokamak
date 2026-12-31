# E10 · Compiler check before the first trajectory

The [initial release](https://github.com/spolu/tokamak/commit/318b04bf06b2002f7f958a7ede4dfbfd79f75168)
passed local Clang tests but failed to build under GCC 13 with
`-O3 -march=native -Werror`. The compiler reported array subscript
8 in the inlined tensor extrapolation. This was an infrastructure
failure before preflight: **zero inputs evolved**, no trajectory
outputs, and no scientific results from that deployment. We archived
the log and retired the resources.

The only solver change is to spell out the same four pairs per axis.
For k = 1, 2, 4 and i = 0,…,7 with bit k clear, i+k sets that bit
and remains in 0,…,7. The new form makes the bound explicit to GCC.
No warning suppression. Axis order and arithmetic stay unchanged.

- Clang with address and undefined-behavior sanitizers: bitwise
  agreement with a bounds-checked implementation of the original
  loops for 4,096 random cells × 8 axis masks × 2 directions ×
  2 payload types (scalar and four conserved variables).
- [Static checks](static.csv) on the 104 previous failures
  reproduced byte for byte.
- Ubuntu 24.04 x86-64, GCC 13.3 and FFTW: both checks and both
  evolution executables now compile with the worker flags.

The [plan](PLAN.md), [method](METHOD.md), inputs, time steps, admission
decisions and scoring criteria stand. One integration per admitted
request. No restart, replacement or parameter search.
