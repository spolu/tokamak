# Reproduce the 32 µs comparison

[Plan](PLAN.md) · [Starting states](STARTS.md) · [Scoring](SCORING.md) · [Code](../../../../e1/gyrofluid/node)

- Plan: `67fb81a55beddb3e550402a73af9d60deeef3ed9`.
- Solver: `9fdc788516d7faf0d771d9b25aae300260e617c8`.
- Program digest: `c3986e9e12d9bcf1d41317ade7c9dfba9958e08800c14cbfbadd71d4c337ec11`.
- Worker binary: `bd60a1a9ce5b7d67e1c74f907f2935ce00e72ae5f0e44711bf841ba0d9f4e19a`.
- [Scoring conventions](SCORING.md) recorded after dispatch, before inspecting any measurements: SHA256 `b9d6c155b9bae5d64206a39d58170c413ba57d847f58932b2eab3544b59df598`. The [radial, timestep and line checks](DETAIL.md) are post hoc.

## Public tables and tests

Use the repository's E1 Python environment, C++17 and Matplotlib 3.11.2. Run from the repository root:

```sh
export PYTHONPATH="$PWD/e1:$PWD"
p=results/E10/gyrofluid/node
python -m pytest -q e1/tests/test_node*.py e1/tests/test_twist*.py \
  e1/tests/test_buffer*.py e1/tests/test_inner*.py
figures=$(mktemp -d)
python "$p/plot.py" "$p" "$figures"
for name in cold phase spectrum; do cmp "$p/$name.png" "$figures/$name.png"; done
```

[The plots](plot.py) use the CSV tables alone. Identical PNG bytes require the same rendering environment. No private inputs are needed for the plots or unit tests.

- `run` is the five-digit training ID. `arm` is cold or radial (measured-slope). `origin` is the first frame and `frame` is absolute. `scheme` C/N identifies the field map. `sub` is the number of SSPRK3 steps per output interval, not steps per µs.
- [Runs](runs.csv) include the last accepted time and the last saved time separately. [Trace](trace.csv) holds the clocks, screen counts, energy and number budgets. The solver uses normalized density n₀ = 2 × 10¹⁹ m⁻³, temperature 100 eV and potential 100 V. Flux-error columns in [errors](errors.csv) are dimensionless. Signs at x12 are −1, 0 or +1. These are not signed profile payloads.
- [Wave summaries](waves.csv) use the early kinetic target k11 NT or k7 PT even after the peak moves. [Spectrum](spectrum.csv) covers all twelve nonzero modes. [Steps](steps.csv) instead reports both solvers’ shares in the kinetic peak **at that clock**. Frequencies are binormal sector modes. The full-domain signed cosine never rolls either pattern.
- [Growth](growth.csv), [replication](replication.csv), [onset](onset.csv), [suppression](suppression.csv), [returns](returns.csv) and [decisions](decisions.csv) keep raw observations and eligibility separate. `1` means yes and `0` means no. Blank means missing, unresolved or not applicable. A blank is not success. `onset_pass` counts missing required observations as non-passes; `onset_physical` requires a clean terminal observation. `amplitude` and `phase` are numerical tests; `passes` also requires the full screen for that save. The combined decision additionally requires timestep agreement.
- [Inner stage totals](intervention.csv), [example residuals](examples.csv), [outer totals](parent.csv), [stops](stops.csv), [declined vertex lines](lines.csv) and [radial phase terms](bands.csv) support the [audit](AUDIT.md). The example table contains only scalar checks, not candidate states. Blocks and events use zero-based indices.

## Archived inputs and outputs

Only for authorized local copies. Run at the report revision with assertions enabled, one numerical thread and a new `WORK` directory outside the public tree. `PRIVATE` is the root containing the original E0 pilot exports and native replay receipts. `PRIOR`, `INNER`, `BUFFER` and `JOB` identify the verified [positive](../positive/REPRODUCE.md), [inner](../inner/REPRODUCE.md), [buffer](../buffer/REPRODUCE.md) and current node job directories. Keep the original plans, input and output archives, extracted members and verification receipts. Neither command evolves the model.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -m 700 "$WORK"
python -m gyrofluid.node.reduce "$PRIVATE" "$PRIOR" "$INNER" "$BUFFER" "$JOB" "$WORK/main"
python -m gyrofluid.node.detail "$PRIVATE" "$JOB" "$WORK/main" "$WORK/detail"
for table in "$p"/*.csv; do
  file=${table##*/}
  if test -f "$WORK/main/$file"; then
    cmp "$table" "$WORK/main/$file"
  else
    cmp "$table" "$WORK/detail/$file"
  fi
done
```

Keep `profiles.csv`, native data, restart arrays, proposals, operational receipts and the raw logs private. The [input builder](../../../../e1/gyrofluid/node/panel.py) checks the four packets, four schedules and two geometry files against both the archived B inputs and the original packet construction. The first interval is the native startup replay; later saves use exact E0 clocks. No endpoint interpolation.

The [launcher](../../../../e1/gyrofluid/node/run.py) used one binary, up to eight CPU lanes, GCC 13, FFTW and binary64 with the [existing compiler flags](../../../../e1/gyrofluid/atlas/run.py). The shared application limit was 9,000 s. The [node entry point](../../../../e1/gyrofluid/node/evolve.cpp) applies the [same plasma connection](../../../../e1/gyrofluid/twist/connection.hpp) and buffered pressure rule in C and N. The full-length output layout differs from the short artificial probes. The worker saved density cell means, x0 states, midplane cuts, traces and selected modal amplitudes. The archive includes initial potential, first full handoff, final state and potential on success, and complete raw proposal on numerical refusal.

## Verification

The [reducer](../../../../e1/gyrofluid/node/reduce.py) authenticates the implementation, member hashes and clock roster, then reconciles accepted and declined work. It checks full fields from charge on **39** states: 16 origins, 16 first handoffs and seven completed endpoints. Independent plane solves check the entire saved potential at origins and successful endpoints. At handoffs only x0, midplane cuts and integrated budgets are available for the potential comparison. The other clocks are **not** full-state reconstructions.

Two reductions and a separate run from the public code reproduced 18 aggregate tables plus the private profile table byte for byte. Independent direct sine/cosine sums checked 171 matched saves, all decisions and 116 resolved target phases. Maximum target cosine difference was 6.1 × 10⁻¹³ and phase difference 1.7 × 10⁻¹⁰ degrees. An independent midplane calculation checked 69,768 scalar readings (171 × 2 × 34 × 6) within 3.64 × 10⁻¹³ in display units. It checked 2,052 pairs of mode amplitudes and 1,410 resolved cosines, with cosine differences below 4.1 × 10⁻¹¹. The [secondary reducer](../../../../e1/gyrofluid/node/detail.py) supplied 325 band, 85 timestep and eight line records; independent sums and dual weights confirmed them.

The 356-test regression covered the new comparison, earlier gyrofluid models and shared reference diagnostics. This verifies the analysis and numerical bookkeeping, not the physical accuracy of the closure.
