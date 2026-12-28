# E10-C8-X1 · How to test the signed response

[Results](README.md) · [Frozen plan](PLAN.md) · [Hardware amendment](HARDWARE.md) · [Kinetic inputs](../x0/METHOD.md) · [Unchanged control starts](../../sep/phase/START.md) · [Scoring code](../../../../e10/c8_x1_score.py)

**Forecasts, not measured responses.** If the empirical propagation rule also predicts the immediate response to changing a pressure gradient, opposite changes should separate the density phases. If the measured pressure only tracks a shared background, the direct response could be zero. The test scores these predictions without using the perturbed endpoints to choose coefficients, weights or sites.

| Signed pair | Predicted separation, RMS | Unchanged repeat separation, RMS |
|---|---:|---:|
| Negative δ · electron | 3.166° | 0.0125° |
| Negative δ · ion | 3.203° | 0.0125° |
| Positive δ · electron | 5.282° | 0.0165° |
| Positive δ · ion | 4.863° | 0.0165° |

Each prediction uses the corresponding species rule. The other species rule predicts no direct response to that perturbation at fixed E. The RMS pools the 36 patch–mode terms before taking a square root; it is **not** the mean of the three [X0 per-mode RMS values](../x0/predictions.csv). All predicted signed angles are negative. The two A repeats are a numerical control, not a population variance estimate.

## From native input to one interval

1. [Preparation](../../../../e10/c8_x1_prepare.py) reconstructs each X0 distribution separately from its original MPI bytes. Check the original and rebuilt digests, headers and the untouched species. Reintegrate the expected native cell means. Load the two unchanged runs per shape and build the original parallel face projection from the Miller deck. The local fixture test uses those means, old potential and synthetic sources. It tests the checker, **not** Gkeyll initialization.
2. [Driver and gates](../../../../e10/c8_x1.py) use the [E3 loop](../../../../e1/freerun/twins_loop.c), constrained to frame 505 and one target. Match the original driver executable text. The initial plan specified the SM89 library. Under the [pre-initialization amendment](HARDWARE.md) the two H100s used one verified SM90 build, with the original solver revision and observation driver. Do not edit the parallel connection or reset the adaptive sources. Native source Hamiltonian moments measure the restart projection, not the pre-restart feedback history.
3. [Execution](../../../../e10/c8_x1_run.py) stops inside the observation loop. The [parallel controller](../../../../e10/c8_x1_parallel.py) checks live GPU placement and synchronizes the two starts of each pair. The checker reads the native diagnostics and clocks, stores them privately and verifies readback. A zero acknowledgement exits without updating. Require eight such starts, then [replay their gates](../../../../e10/c8_x1_check.py) and verify the gate receipt off host. In a separate pass each identical input must again pass the gate before acknowledgement permits the first update. Any failure stops the sequence. No automatic retries of submitted continuations.
4. Use the actual frame-506 time of each original simulation, not a rounded clock. Verify each accepted step, endpoint cap and RK accounting: RHS calls = 3 × accepted steps + 2 × stage-2 failures + stage-3 failures. Retain the full signed fields, including invalid samples. Only complete panels with a verified off-host manifest, adaptive logs, eight preflights, eight new starts and eight endpoints enter the response analysis.

The [plan](PLAN.md) fixes the numerical thresholds. Compare each restarted source with every earlier start of that shape. Use all DG coefficients of each stored source diagnostic, normalizing the parallel momentum difference by the reference source-density norm times species mass and a velocity scale (10⁶ m/s electrons, 10⁴ m/s ions). Density and Hamiltonian comparisons use their own reference norms. These are native output comparisons, not a separate measurement of heating power.

## Signed angles and controls

At x=4…7 and z=2…13, average common density over each 2×2 block in x,z. Keep all 24 y cells. Compute positive Fourier coefficients for k=3,4,5 with the negative-exponent transform, in X0's analytic-signal normalization. Check against direct sine and cosine sums. For each branch let

$$C_k=Z_{506,k}\overline{Z_{505,k}},\quad a=\arg(C_+\overline{C_-}),\quad r=\arg(C_{A0}\overline{C_{A1}}),\quad w=\sqrt{|C_{A0}|\,|C_{A1}|}.$$

Use principal angles. Each branch has its own native start. The prediction is

$$p=-\frac{2\pi k\Delta t}{L_y}\gamma_s\,[S_s(+)-S_s(-)],\quad \gamma_e=0.5,\quad \gamma_i=-0.6854928432463464.$$

Reconstruct the initial drift difference from X0's predicted pressure means and the unperturbed density, with signed charge and native geometry. Require agreement with every published X0 mean, weighted RMS and A-repeat RMS. No velocity from an evolved branch enters p.

- For each shape and species pool $L(b)=\sum w\,2\sin^2[(a-b)/2]$. Independently check the same sums with wrapped differences of direct Fourier phases and $1-\cos$. Report $1-L(p)/L(0)$ and $1-L(p)/L(-p)$. A zero denominator gives an undefined gain, not a dropped comparison.
- Report RMS $\sqrt{\sum w a^2/\sum w}$ and signed projection $\sum w a p/\sum w p^2$. A projection of one means the component along the predicted change has the predicted size; orthogonal errors may remain. Never rescale p by this measurement.
- Require RMS above five times the A-repeat RMS on both shapes. For **direction**, also require positive projection and lower loss than reversal on both. For **fixed amplitude**, require lower loss than both zero and reversal on both. These are different questions. Individual modes are diagnostics, not alternate primary tests.
- Compare the full plus-minus field difference, A-repeat difference and the displacement of the perturbed midpoint from the A midpoint. Use native SI cell means for common density, potential, both transverse E×B components, y-mean binormal velocity and gradients of y-mean perpendicular pressure. Report the target, the other 32 radii across all z (including compensating shoulders, as in X0), and the whole grid. None of these post-initialization quantities modifies the prediction.

An accepted directional response need not support the fixed amplitude. Either response could involve pressure fluctuations, compensating gradients, higher moments, electric-field feedback or sources. A single interval at two initial states cannot identify an equilibrium mechanism.

## Reproduction

Public tests: `PYTHONPATH=e1:. e1/.venv/bin/python -B -m pytest -q -c e1/pyproject.toml e10/test_c8_x1*.py`. They exercise the all-arm barrier, injected failures, clock caps, sign and phase wrapping, null and reversed predictions, and the two-shape decision.

For custodians of the verified private data, use the [E1 environment](../../../../e1/README.md) and fresh output directories. ROOT contains the original controls and X0 materials. FOLDER contains the frozen reference files and the authenticated mirror of the private panel, logical ID `e10/c8-x1-01/panel/`. None of these commands launches the solver.

```sh
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
e1/.venv/bin/python -B -m e10.c8_x1_prepare "$ROOT" "$FRESH"
e1/.venv/bin/python -B -m e10.c8_x1_score "$ROOT" "$FOLDER" "$OUT"
e1/.venv/bin/python -B -m e10.c8_x1_verify "$ROOT" "$FOLDER" "$OUT" "$CHECK"
```

The [independent checker](../../../../e10/c8_x1_verify.py) uses the prescribed 10% gradient separation on the unchanged A0 start, not the measured overlay moments. It sums the raw Fourier coefficients directly, divides successive coefficients to get each phase, wraps angle differences and scores half the squared distance between unit phasors. It checks all four pooled and twelve modal rows, the original decisions and the sign counts. The supplemental [source table](source-endpoints.csv) is post hoc: divide each endpoint plus-minus norm by the arithmetic mean of the two endpoint norms to avoid the very small initial scale. No decision uses this table.

Rebuild the figure solely from `response.csv`:

```sh
(cd e1 && uv run --locked --with matplotlib==3.11.2 python -B ../results/E10/c8/x1/plot.py)
```
