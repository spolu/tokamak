# E10 · Surface integration and mode accounting

[Results](../results/E10/surface/README.md) · [Plan](../results/E10/surface/PLAN.md) · [Post-hoc checks](../results/E10/surface/CHECKS.md) · [Local reference method](CHANNELS.md)

## Reproduction

Public tables and figures, from the repository root with the E1 environment:

```sh
set -eu
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
py=e1/.venv/bin/python
src=results/E10/surface
tmp=$(mktemp -d)
$py -B -m e10.surface_summary "$src" "$tmp"
for k in summary fractions transport; do cmp "$src/$k.csv" "$tmp/$k.csv"; done
$py -B -m pytest -q -c e1/pyproject.toml --tb=short e9 e10
(cd e1 && uv run --offline --locked --no-sync --with matplotlib==3.11.2 python -B ../results/E10/surface/plot.py)
```

To recompute from **authorized offline data only**, use the [trusted E0 receipt map](CHANNELS.md#authorized-offline-inputs-only) and the original [pilot and validation caches](transport.py). No model, remote storage or raw archive access. Keep inputs private. The destination must be new.

```sh
umask 077
d=.cache/e10-surface-repeat
$py -Bu -m e10.surface_panel "${PANEL:?private offline index required}" e1/.private "$d"
$py -Bu -m e10.surface_check e1/.private "$PANEL" "$d"
$py -Bu -m e10.surface_summary "$d" "$d"
for file in "$d"/*; do cmp "$file" "$src/${file##*/}"; done
```

## Matched samples

[surface_panel.py](surface_panel.py) authenticates the train220 and validation16 E0 cuts through [channels.py](channels.py); the 16 test simulations remain sealed. There are 116 opposite-sign pairs plus four runs without partners. The local measurements reuse `common` (last 200 shared nominal 2 µs slots within each κ and |δ| group, all available powers), its two halves, and each run's own terminal 200 slots. Never average across solver revisions. Each pair gets equal weight regardless of duration.

The full-field panel is smaller: [eight pilots and 16 validation simulations](../e1/freerun/fidelity.py), restricted to authenticated 200-frame tails, checked against receipt clocks and marker digests. The pilots have both `moment9` and native temperatures; validation tails have `moment9` only. All full-field windows use revision `6362e2a19fa5`. `overlap` intersects each pair's nominal slots, requiring contiguous support, <0.05 µs slot error and ≥60 common frames. No interpolation. `early` gets floor(n/2) frames and `late` the rest. `terminal` uses 200 per run regardless of age.

| κ, absolute δ | 0.1 MW | 0.5 MW | 1 MW | 5 MW |
|---|---:|---:|---:|---:|
| 1.2, 0.15 | 120 | 172 | 173 | 165 |
| 1.7, 0.60 | 97 | 80 | 75 | 60 |
| 1.8, 0.60 | 176 | 167 | 151 | 156 |

Numbers are frames **per run**. Pairs share nominal ages, different rows and powers need not. The 12 pairs belong to the earlier 24 pairs. Neither powers, radii, adjacent cells nor successive frames constitute independent geometry replications.

## What the integral measures

[surface.py](surface.py) uses contravariant radial velocity on a field-aligned grid. Coordinates x, y, z have units m, m, rad. x is a flux label, not physical distance along every surface normal. For density n and potential φ, with covariant components of the magnetic unit vector b, Jacobian J and field magnitude B:

$$v^x=(b_y\partial_z\phi-b_z\partial_y\phi)/(JB),\qquad D_B=(b_y\partial_z B-b_z\partial_y B)/(JB^2).$$

Use the exported `bmag`, not `bmag_corn`. The geometry terms here are constant along y, checked on every run. Cell averages use finite differences, not DG fluxes. At each t,z subtract the binormal mean only. Average the resulting products over time, then sum z. For $G_z=\langle\overline{(n-\bar n)(v^x-\bar v^x)}\rangle_t$ the shell rate is

$$I=\sum_z M_z G_z,\qquad M_z=3 L_y\,\Delta z\,J_z.$$

A contravariant velocity already contains the projection onto ∇x. Adding another normal factor would double count it. The factor three repeats the simulated 120° sector, not three independent samples. $\sum_z M_z$ estimates $dV/dx$, not physical area in general. `normalized_G` and `normalized_low` subtract each shape's rate divided by **its own** measure. Shell rates are in 10²⁰ particles/s; normalized and local quantities in 10²⁰ m⁻² s⁻¹. All Δ columns use NT − PT. Radial centers relative to the LCFS are $(i+0.5-12)\,0.12/36$ m. The x=12 cell starts at the LCFS, x=11 ends there. A shell crossing rate on open lines does not include losses through the parallel ends.

### Boundaries

- Primary: 24 equal-width periodic y cells, centered y derivative. The legacy E0 ring uses half endpoint weights and one-sided endpoint derivatives; `uniform` changes the weights alone. `bridge.csv` reproduces the legacy ring on the surface panel. `ring8_*` uses periodic y for both weights and derivatives.
- Centered z differences inside the grid. At x≥12 field lines meet the limiter. Use one-sided derivatives at z endpoints, never connect them; no fabricated sheath values. At x<12, the [Miller deck](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/tcv_miller_scan_input.c#L1136-L1151) evaluates each shift callback at **one end**. Up/down symmetry gives $\alpha(r,\pm\pi,0)=\mp\pi q(r)$ to the deck's endpoint tolerance. The [revision's donor](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/zero/bc_twistshift.c#L211-L223) uses target minus shift. Thus `deck` samples the opposite end at y + 1.5q periods for the lower ghost and y − 1.5q for the upper. Use $q=1.2+1.4(r/a)^2$ at the radial cell center. Fourier translation retains the real Nyquist cosine. This approximates a boundary for **averages**, not the solver's projection of subcell DG fields or its potential continuity constraint.
- Controls: `turn` uses the full map identification ±3q; `open` uses one-sided z even on closed lines; `archive` also uses E0 one-sided binormal endpoints, but shell sums retain uniform cell widths; `y_only` drops the z derivative of φ. With the latter, $V=|b_z/(JB)|\,|\sin(2\pi k/24)|\,\Phi/\Delta y$ for potential RMS Φ. `potential.csv` splits the velocity term into Φ and the geometry conversion. None is a solver-resolution experiment.

## Where the difference enters

[Modal definitions](ALIGNMENT.md#identities-and-checks): center the fields, multiply by √w, apply an orthonormal rFFT and one-sided multiplicities (1 for DC and Nyquist, 2 elsewhere). Take the real cross-spectrum **before** averaging angles. `low` = k=1–2, `mid` = 3–5, `high` = 6–11, `ends` = 0 and 12; `rest` in the independent sweep combines high and ends. The simulated sector excludes global toroidal n=1,2. Equal k need not denote equal physical wavelength across shapes.

For each of k=1,2 at each z, let X,Y denote density and velocity coefficients including the square root of the multiplicity. Time RMS amplitudes are N,V. Set $O=\langle |X||Y|\rangle/(N V)$ and $A=\Re\langle X^*Y\rangle/\langle |X||Y|\rangle$. O measures temporal amplitude overlap; A is the amplitude-weighted cosine of relative phase. No division at individual zero-amplitude frames. Split $M N V O A$ using the exact midpoint difference identity successively on M, A, O and N × V. Sum contributions over k and z **after** splitting. `order_*` averages over all replacement orders by integrating the product gradient on the segment from PT to NT. Three Gauss–Legendre nodes integrate the degree-four polynomial exactly; [tests](test_surface.py) compare all 120 permutations. Results describe a difference, not a phase intervention.

[surface_check.py](surface_check.py) independently evaluates the 12 non-DC modes by complex exponentials, differentiates potential coefficients and cancels J algebraically. For each k the y term is the product of $-3L_y\Delta z\, b_z/B$ and the corresponding covariance of n with $\partial_y\phi$. `*_geom` and `*_fields` give the midpoint terms of this product at fixed z. `*_parallel` is the residual from the z derivative in **radial** drift, not parallel exhaust. `*_spectral` replaces the centered y symbol by the continuum wavenumber (zero Nyquist), retaining the z term. The coefficient split and the five-factor split are alternatives, not additive. The angular control partitions contributions by z = ±π/2 or by the Miller major-radius midpoint, solving $z+\arcsin(\delta)\sin z=\pi/2$ for the positive boundary. Split crossed cells in proportion to angular width.

## Signed channels and integrity

`N` in the **energy table** denotes number flux, not the modal amplitude. Compute the turbulent and mean E×B parts plus $m_s M_{2\perp} D_B/(2q_s)$, using signed charge and the perpendicular pressure moment directly. `K` transports $m_s(M_{2\parallel}+M_{2\perp})/2$ by E×B only. It includes parallel bulk energy. `nativeN` and `F` on the pilots use the [E0 native particle and transported thermal diagnostic](CHANNELS.md#windows-and-measures), not ratios at nonpositive densities. `K` and `F` in kW. No substitutions, clipping or deletion. The native four-pair mean signed ion particle difference differs from the moment form by +0.008 inside and +0.057 outside in rate units.

`validity.csv` counts each channel; `leverage.csv` counts the union of nonpositive ion density or directional temperature in the matched window. Direct contributions use unmodified binormal means. For the low band the additive allocation is half the sum of projected density times full velocity fluctuation and full density fluctuation times projected velocity. This retains all cells; it does not bound indirect effects of nonphysical states. `largest` is the signed contribution of the largest-magnitude cell-time sample **after** time and geometry weighting. The extreme first-open-shell temperature result also appears when summing the archived E0 ion thermal field directly (18.020 MW; largest single contribution 17.632 MW).

[Audit](../results/E10/surface/audit.json): maximum relative disagreement with analytic Miller $dV/dx$ 0.044%. Maximum absolute band difference versus the independent four-shell reconstruction <5×10⁻⁸ in rate units after CSV rounding. Native pilot particle and thermal field checks with the original archive stencil had maximum relative RMS <1.6×10⁻⁶. Agreement verifies the calculation, not physical validity.

## Table index

[Public directory](../results/E10/surface/). `local.csv` contains the outboard k=1,2 factors and controls; `local-radii.csv` covers three sites. `surface.csv` contains the paired results for four primary shells by window, `angles.csv` their matched angular contributions, `bridge.csv` the legacy reference, `controls.csv` and `potential.csv` the stencil and conversion checks. `radial.csv` covers 34 interior cells × 12 pairs × four windows. `halves.csv` gives angular partitions. `energy.csv`, `transport.csv`, `validity.csv`, `leverage.csv` and `audit.json` cover signed channels and integrity. [surface_summary.py](surface_summary.py) rebuilds `summary.csv`, `fractions.csv` and `transport.csv`. For each run $f=G_{1:2}/G$ uses the outward **turbulent** channel only. `via_total` and `via_fraction` split Δ(fG). `larger_rise_NT` tests the difference in f between cells 26 and 5, NT versus PT. `strict_crossing` requires Δ modes 3–5 to exceed Δ modes 1–2 at x=5 and the reverse at x=26. These radial comparisons were post-hoc.
