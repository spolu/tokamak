# E10-C8-X2 · Measurement and reproduction

[Frozen plan](PLAN.md) · [X1 benchmark](../x1/README.md) · [Runner](../../../../e10/c8_x2_run.py) · [Audit](../../../../e10/c8_x2_check.py) · [Phase analysis](../../../../e10/c8_x2_response.py) · [Tables](../../../../e10/c8_x2_score.py)

## What counts as a delayed response?

We test whether knowing the instantaneous pressure-gradient difference helps predict the **next change in relative phase** beyond what the instantaneous electric-drift difference already predicts. This is not a forecast of the next 32 µs from one observation. The primary contrast uses the last eight individual intervals, **not** the phase change between the start and the end.

As in [X1](../x1/METHOD.md), take the analytic signal of common density in units of 10¹⁹ m⁻³. Average each 2×2 block of native x,z cells before the transform, retaining the 24 samples around y. Positive k=3…5 coefficients are twice the corresponding orthonormal Fourier coefficients. For each adjacent pair of frames use $C=Z_{j}\overline{Z_{j-1}}$ for each trajectory. Let $a=\arg(C_+\overline{C_-})$, $r=\arg(C_{A0}\overline{C_{A1}})$ and $w=\sqrt{|C_{A0}| |C_{A1}|}$. A0 and A1 are new, independent restarts from identical distributions on this host. All four forecasts use the same control weights for each comparison. No bin is removed based on amplitude or outcome.

Compute E and S independently on each branch at the **beginning** of each interval. Use signed charges, $p_{\perp s}=m_s M_{2\perp s}/2$, the native mean profiles, actual clock differences, and the original [D drift convention](../diamagnetic/METHOD.md). For $F=-2\pi k\Delta t/L_y$, form $e=F(E_+-E_-)$ and $p=F\gamma_s(S_{s+}-S_{s-})$, with the [X1 coefficients](../x1/METHOD.md). Replace +/− with A0/A1 to get the pressure-repeat prediction. The frozen score compares the four predicted contrasts $0,e,e+p,e-p$ using $\sum w\,2\sin^2[(a-\text{prediction})/2]$. Gains are one minus loss ratios. Angles are principal values, including in the RMS and projection diagnostics. Undefined ratios are labeled, not assigned a favorable score. The signed projection is $\sum w\,\mathrm{wrap}(a-e)\,\mathrm{wrap}(p)/\sum w\,\mathrm{wrap}(p)^2$. No coefficient is learned from it.

- **`response.csv`**: `step` uses each adjacent pair and the four disjoint windows in the plan. `net_initial` compares the start to each endpoint using the initial velocity contrast held constant. `net_path` uses the sum of the actual left-endpoint velocity contrasts times their intervals, wrapping only after accumulation. Both net diagnostics recompute C and weights relative to frame 505. `pair_cos` and `repeat_cos` average the cosine of the phase differences, not field correlations. The `signed` columns are weighted means of principal angles; other angles are weighted RMS. A pooled late row has 288 correlated patch–mode–interval terms. They are not independent replicates.
- **`replication.csv`**: first interval only, using the original X0 prescribed change, not the realized electric-field difference. `new` uses the new H100 weights and repeat gap, `X1` the original L40S controls. This separates a change of weights from a changed response. The primary delay decision instead compares `step` first and late under the same conditional rule.
- **`fields.csv`**: native SI means, RMS differences of the two edits and of the two unchanged runs, and the displacement of the edited midpoint from the unchanged midpoint. `pe` and `pi` are local perpendicular pressures. `grad_pe` and `grad_pi` use their y means. For the targeted gradient, retention is the ratio of contrast norms to the initial norm; alignment is its cosine with the initial contrast. Whole grid, target and radial shoulders follow X1. `lead` counts 2 µs intervals from 505.
- **`sources.csv`**: compare native source DG coefficients at the same time. Normalize by the norm of the control midpoint, or for near-zero parallel momentum by its density norm times mass times 10⁶ m/s for electrons or 10⁴ m/s for ions. This avoids comparing the evolved source against a near-zero startup source. `amplitudes.csv` gives RMS density coefficient magnitudes over the target patches, by mode and pooled.
- **`audit.csv`**: `check` is an initialization-only process. `00` is a fresh start for continuous evolution, `01`…`16` its observations. Statistics and elapsed clocks are cumulative within each process. `summary.json` reports both-shape tests. Interpret the late decision alongside pressure retention, repeat gaps and decorrelation; a loss of support is not evidence of zero physical response.

## Reproduction

Public tests use the [E1 environment](../../../../e1/README.md):

```sh
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
e1/.venv/bin/python -B -m pytest -q -c e1/pyproject.toml e10/test_c8_x2*.py
```

Custodians of the verified private data can regenerate the 17-clock references and replay the audit and reductions. ROOT contains unchanged and X1 evidence, FOLDER the pinned runtime, `w01/staged.json` and authenticated `w01/` mirror of `e10/c8-x2-01/panel/`. Use fresh output directories. The [independent check](../../../../e10/c8_x2_verify.py) uses native DG stencils, direct trigonometric sums, coefficient ratios and squared phasor distances. No command initializes or advances Gkeyll.

```sh
e1/.venv/bin/python -B -m e10.c8_x2_prepare "$ROOT" "$FRESH"
e1/.venv/bin/python -B -m e10.c8_x2_score "$ROOT" "$FOLDER" "$OUT"
e1/.venv/bin/python -B -m e10.c8_x2_verify "$ROOT" "$FOLDER" "$OUT" "$CHECK"
```
