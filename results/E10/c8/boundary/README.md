# E10-C8-B · The half-electron rule does not survive the changed connection intact

**The frozen rule failed its transfer test.** On closed surfaces, the late advantage over measured E×B fell from **56.6% to 1.5%** in negative triangularity and from **+8.7% to −33.9%** in positive triangularity. The largest change was at binormal mode 5. Modes 3 and 4 still benefited from the correction in both shapes.

[Plan](PLAN.md) · [Post-hoc spectrum check](BANDS.md) · [Data source](../../sep/phase/README.md) · [Figure](boundary.png)

![Closed-surface phase gain and complex density error contributions in the two shapes](boundary.png)

## What changed?

The [completed E10-SEP-B experiment](../../sep/phase/PLAN.md) restarted the same kinetic state within each shape at frame 505. There are two unchanged trajectories (A0 and A1) and one trajectory with an extra half-sector translation at the parallel connection (B) per sign of triangularity. This changes where a field line reconnects on the closed side, reversing the imposed boundary factor for odd binormal harmonics, not even ones. It does not impose a new temporal frequency. It is an artificial diagnostic, **not** a proposed correction to the original boundary.

We asked a separate question: does the [R pressure rule](../replication/README.md) predict the next 2 µs of Gkeyll density motion after that intervention? We use each branch’s **own** measured electric drift E and signed electron pressure drift Sₑ at every origin. No new fits or evolution. The primary window is eight consecutive one-step predictions with targets +18 to +32 µs, not an autonomous 32 µs forecast.

| Closed region | E-only skill | E + ½ Sₑ skill | Gain vs E | Gain vs 1.25 E |
|---|---:|---:|---:|---:|
| Negative · A0 | 72.1% | 87.8% | +56.5% | +34.7% |
| Negative · A1 | 72.0% | 87.9% | +56.6% | +35.0% |
| Negative · B | 54.0% | 54.7% | **+1.5%** | −0.6% |
| Positive · A0 | 65.1% | 68.1% | +8.6% | −19.1% |
| Positive · A1 | 65.1% | 68.2% | +8.7% | −19.1% |
| Positive · B | 45.4% | 26.9% | **−33.9%** | −21.9% |

Skill is reduction in phase loss vs no motion. Gain is reduction in the remaining loss vs the specified control. The original positive-triangularity trajectories **already lose to 1.25 E**; the intervention did not cause every failure. The [frozen test](PLAN.md) required wins against both controls on all six branches. The B shifts in gain vs E were −55.1 and −42.6 percentage points, much larger than the gaps between A repeats (0.085 and 0.096 points). [Scores](scores.csv) · [Repeat contrasts](contrasts.csv)

- **Not just the end cells.** Restricting to z=2…13 gives shifts of −43.8 and −40.1 points. Using actual time intervals instead of 2 µs gives −55.1 and −42.6 points on full z.
- **The response evolves.** In the first eight steps the gain vs E shifts from +52.7% to +32.1% in negative triangularity but from −6.7% to +11.6% in positive triangularity. Across all 16 it shifts from +54.5% to +16.6% and from +1.6% to −12.0%, respectively.
- **A fixed offset is not a full explanation.** The spatial map calibrated on the eight original pilots beats ½ in all six late closed cases. Its own skill nevertheless falls from 89.7% to 58.8% and from 76.6% to 56.6%. In the [descriptive sweep](sweep.csv), the best tested α in E + α Sₑ changes from 0.5 and 0.2 respectively to 0.9 in both B runs. The curves are not monotone. Do not treat 0.9 as a new calibration.

## Which wavelengths account for the difference?

| Gain vs E | Negative A mean | Negative B | Positive A mean | Positive B |
|---|---:|---:|---:|---:|
| Mode 3 | +44.1% | +77.2% | +67.4% | +79.2% |
| Mode 4 | +74.5% | +79.4% | +90.5% | +90.1% |
| Mode 5 | +74.5% | **−35.0%** | +89.8% | **−218.1%** |

For positive B, the half rule has **3.18× the mode-5 phase loss** of E. The mean of the mode 3 and 5 gains minus the mode 4 gain moves by −43.0 and −147.7 points, respectively, beyond the repeat differences. Both 3 and 5 receive the odd-mode boundary reversal, yet their gains move in opposite directions. A single odd/even multiplier is insufficient.

**Post hoc:** independently remove each harmonic from both density endpoints, keeping the velocity predictions fixed. Removing mode 5 changes the B gains vs E to **+44.3% and +64.0%**. It is the only one of 12 deletions that restores both comparisons in both B runs. Keeping only modes 1–4 gives +72.5% and +85.1%. Adding mode 5 back gives +3.9% and −67.2%. This changes the target; it does not rescue the original decision. Positive A also depends on mode 5: removing it there turns the gain negative. [All removals](bands.csv)

Spatial phase errors are not additive by mode. For an exact accounting we separately decompose **complex squared error**, including amplitude, using Parseval. In positive B, mode 5 carries 34.3% of origin fluctuation power and alone adds 67.2% of the entire E-only complex error. Other modes offset some of that increase: the net cost is 23.1%. In negative B, mode 5 adds 15.6% but the net gain is 8.2%. In positive A, mode 7 was costly before the shift. [Full budget](complex.csv)

## Scope and next decision

The [I/R preference for electrons on levels and ions on changes](../identification/README.md) is not uniform here. Across the 16 closed-region modal rotations, the half rule beats the signed ion proxy by 2.5–2.7% in negative A and 14.9% in positive A. It loses by 8.1% and 27.3% in B. For differences between rotations, the advantage is small and mixed, from −2.3% to +0.6% across arms. [All 120 time pairs per arm](changes.csv)

This is one start per sign at κ=1.8, |δ|=0.60, 0.5 MW. A sudden change of connection can produce a transient. The result establishes sensitivity of this diagnostic, not a universal boundary effect, the cause of the original pressure relationship or a steady-state transport law. [X0](../x0/README.md) keeps the original connection fixed. A later pressure experiment should retain the full-grid score and separate modes 3, 4 and 5 rather than attributing a combined response solely to pressure.

## Verification

Rechecked all six manifests, native moments, 102 assigned boundary traces, and solver clocks. Maximum relative restart moment error 6.57×10⁻¹³. Recomputed potential changes at restart are retained. The mean density denominators were positive; all nonpositive samples retained. [Audit](audit.csv) · [Decision](summary.json). Direct 24-point Fourier synthesis, native differences and explicit angles reproduced 42,948 comparison sums within 1.37×10⁻¹³ relative. The direct Fourier-series coefficients need a factor √24 to match unitary DFT amplitudes; the initial check detected this normalization difference. The post-hoc calculation separately verifies all cuts and Parseval sums.

Use the [R conventions](../replication/METHOD.md), preceding times only, over 96 intervals. [Source](../../../../e10/c8_boundary.py) · [Band audit](../../../../e10/c8_boundary_bands.py). With authenticated private ROOT, a fresh D alongside the D-study calibration folder, and the original frozen E10-SEP-B receipt map:

```sh
set -eu
umask 077
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
py=e1/.venv/bin/python
"$py" -B -m e10.c8_boundary "$ROOT" "$D" "$D/scored"
"$py" -B -m e10.c8_boundary_bands "$ROOT" "$D" "$D/bands"
# Public tests and plot
"$py" -B -m pytest -q -c e1/pyproject.toml e10/test_c8_boundary.py
(cd e1 && uv run --locked --with matplotlib==3.11.2 python -B ../results/E10/c8/boundary/plot.py)
```

[Hoffmann et al., TCV scan](https://doi.org/10.1088/1741-4326/ae4eff). Local data reuse only; no new cloud expenditure, model updates, solver runs or test access.
