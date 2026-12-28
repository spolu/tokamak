# E10-SEP-C · Full-turn operator gate

**28 December 2026 · Passed before GPU allocation.** The native DG boundary operator agrees with an independent translation using twice the published callback. This is a fixed-state check, **not a result about evolving plasma**.

[Plan](PLAN.md) · [CPU measurements](operator.csv) · [Native harness](../../../../e10/sep_twist.c) · [Direct comparison](../../../../e10/sep_turn_operator.py) · [Kinetic driver](../../../../e10/sep_turn.py) · [Full-turn readout](../../../../e10/TURN.md)

| Maximum relative discrepancy or error | A · published | C · full turn |
|---|---:|---:|
| Native versus independent P1 integration | 1.20×10⁻¹³ | 5.28×10⁻¹³ |
| Forward then inverse versus original | 0.687 | 0.845 |

Upper bounds rounded upward. For NT and PT at κ=1.8 we tested both edges and both polynomial spaces (3D and 3x2v), each with a constant and all 12 sector harmonics: **104 cases**. The distribution-function test uses two velocity cells with independent values, including all 48 hybrid coefficients; all fixed velocity and z factors receive independent x,y projections. The constant survives. The harmonic inputs have arbitrary subcell slopes (seed 505), not fitted plasma profiles. Each residual uses the input L² norm. No fitted shift, no sequential application of the half-turn operator.

A projected translation can lose unresolved subcell structure. That loss need not cancel under an inverse translation. C also doubles the radial shift gradient. These differences are reasons **not** to interpret C as a pure phase test or the round-trip errors as measured transport losses. The earlier [half-period test](../phase/README.md) preserved this gradient.

The driver checks the assigned potential trace at every observation before acknowledging it. On all 102 previously verified A and B observations, this check recovers the assigned connection to within 3.01×10⁻¹² relative error; none matches C (minimum C residual above 1.08). The four unchanged controls and both B results are reused, not rerun.

## Reproduction

Use the [same source and E1 environment](../../../../e10/PHASE.md#local-verification). On macOS, with the original solver tar unpacked at `$SOURCE`:

```sh
set -eu
umask 077
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
tmp=$(mktemp -d)
bash e10/sep_twist.sh "$SOURCE" "$tmp/build"
e1/.venv/bin/python -B -m e10.sep_turn_operator "$tmp/build/twist" "$tmp/check"
cmp "$tmp/check/operator.csv" results/E10/sep/turn/operator.csv
e1/.venv/bin/python -B -m pytest -q -c e1/pyproject.toml e10/test_sep_turn.py
```

The two local matrices are numerical lookup tables for the before-acknowledgement check. Only the aggregate table is published. Different compilers or BLAS libraries can change the last digits. The scientific tolerance is 10⁻⁹, not bitwise agreement across systems.
