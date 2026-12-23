# E10 · Reproduce the particle and thermal flux comparison

[Results](../results/E10/channels/README.md) · [Plan and subsequent checks](../results/E10/channels/PLAN.md) · [E0 train220](../results/E0/train220.md) · [Earlier spectral definitions](ALIGNMENT.md#identities-and-checks)

## Public checks

Use the [E1 environment](../e1/README.md) from the repository root. No private data needed. [channel_summary.py](channel_summary.py) rebuilds the four paired tables from the public run aggregates. [test_channels.py](test_channels.py) also checks signs, units, decompositions, shape coverage, adjacent rings, scan clocks and the principal counts.

```sh
set -eu
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2
py=e1/.venv/bin/python
src=results/E10/channels
out=$(mktemp -d)
$py -B -m e10.channel_summary "$src" "$out"
for k in summary joint budget mirror-summary; do cmp "$src/$k.csv" "$out/$k.csv"; done
$py -B -m pytest -q -c e1/pyproject.toml --tb=short e9 e10
(cd e1 && uv run --offline --locked --no-sync --with matplotlib==3.11.2 python -B ../results/E10/channels/plot.py)
```

## Authorized offline inputs only

`PANEL` points to a trusted private JSON map, keyed by five-digit run ID. Each entry supplies `marker` (local `_verified.json` path), `pin` (its independently verified SHA-256), and local paths under the keys `core/index.json`, `extended/index.json`, `stability.npz` and `reference.npz`. For the expansion, we reconstructed local marker bytes from the verified E0 extraction and object-readback records and matched both the independent verification digest and the completion digest. Never derive trust from the payload being checked. [channels.py](channels.py) requires exactly the [train220 roster](../e1/forecast/e5_panel.py) and the frozen validation16. It verifies marker identities, checksums, controls, clocks, revisions, field names, quadrature and agreement between the all-frame and final-200 cuts. No archives, remote calls or test exports. The adjacent-ring check also needs the authenticated pilot and validation tails and geometry used by [transport.cases](transport.py).

Use a new private destination. Never publish receipts, local maps, field data or frame histories.

```sh
set -eu
umask 077
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
py=e1/.venv/bin/python
d=.cache/e10-channel-replay
$py -Bu -m e10.channels "${PANEL:?private offline index required}" "$d"
$py -Bu -m e10.channel_control "$PANEL" e1/.private "$d"
$py -Bu -m e10.channel_scan "$PANEL" "$d"
$py -Bu -m e10.channel_summary "$d" "$d"
for file in "$d"/*; do cmp "$file" "results/E10/channels/${file##*/}"; done
```

## Windows and measures

- **Support.** Match runs at fixed κ, |δ| and power. `original` = 24 earlier pairs, `new` = 92 more, `all` = both. Four runs lack an opposite sign. All 236 contribute to clock checks; all 232 matched runs contribute to every primary comparison. Positive values point outward; Δ = **NT minus PT**. Each pair gets equal weight. No inference from independent frames or independent powers.
- **Windows.** `common` = last 200 shared nominal 2 µs slots in the final revision for all available runs at fixed κ and |δ|. `early` and `late` = first and last 100 of these. `terminal` = each run's own last 200; `paper` = its last 100, matching the paper's duration, not its full analysis. No interpolation. Group endpoints vary from 1,040 to 1,988 µs. Maximum absolute clock error 0.04752 µs; largest paired mismatch on `common` 0.04170 µs.
- **Location.** [E0](../e0/reference.py) uses the nearest grid **edge** index, then reads a cell average. At radial indices 5, 12 and 26 (`edge`, `sep`, `SOL`), z index 8 starts at zero. Index 7 ends there. A nominal separatrix or midplane sample is not a value interpolated onto that surface. Average over the 24 binormal cells with normalized Jacobian weights, halving both endpoint weights. Time weights are equal.
- **Variables.** Suffix `i` or `e` identifies species. Density `n` in 10²⁰ m⁻³, scalar `T` in eV, particle fluxes in 10²⁰ m⁻² s⁻¹, thermal fluxes in kW/m², thermal density `U` in kJ/m³ and `uN`, `uF` in m/s. `Fsum`, `Qsum` sum the two species; `uFsum` divides their summed F by summed U. The signed diagnostic includes the [E0 radial E×B and grad-B terms](../e0/physics.py), not every term in the kinetic energy equation.

Let $v$ be radial E×B velocity, $g_s$ the signed magnetic drift (the E0 geometric multiplier times ± perpendicular temperature), $\Gamma=n(v+g_s)$ and $u=1.5 e n T$. Use SI inputs except temperatures in eV. Angle brackets average over time and binormal position; a bar averages over the latter at one snapshot.

| Output | Definition |
|---|---|
| `G`, `flow`, `gradB` | Time means of $\overline{nv}-\bar n\bar v$, $\bar n\bar v$ and $\overline{n g_s}$; sum = `Gamma`. |
| `joint_G`, `rho_nv`, `rho_TGamma` | Joint time/binormal covariance of n and v, and joint Pearson correlations of n with v and T with Γ. |
| `F`, `C`, `Q` | $1.5e\langle T\Gamma\rangle$, $1.5e\langle T\rangle\langle\Gamma\rangle$ and $1.5e\operatorname{cov}(T,\Gamma)$. F = C + Q. |
| `uN`, `uF` | $\langle\Gamma\rangle/\langle n\rangle$ and $F/\langle u\rangle$. Not propagation speeds. |
| `G_low`, `rho_low`, `rho_snapshot` | Time means of $H(c_1+c_2)$, $c_1+c_2$ and $\rho$ from the [snapshot decomposition](ALIGNMENT.md#identities-and-checks). $H=\sigma_n\sigma_v$. This uses the **full** fluctuation amplitudes to normalize each mode. `rho_low` is a contribution to ρ, not a correlation normalized within the band or a phase angle. |

For [Hoffmann et al., Eqs. 10–12](https://arxiv.org/pdf/2605.01117v3#page=9), use the measured radial spacing $\Delta x=7(0.12/36)$ m rather than the nominal $0.1a$. Set $X'=(X_{sep}-X_{edge})/\Delta x$, $R/L_X=-R_{axis}X'/X_{edge}$, $D=-\langle\Gamma\rangle_{sep}/n'$ and $\chi=-Q_{sep}/(e\langle n\rangle_{sep} T')$. Means precede spatial differencing. `dn_dx`, `dT_dx` use the density and temperature units above per metre. D and χ are signed m²/s. `Tedge_sep` and `Tsol_sep` divide the specified run's window means, not ensemble means. These ratios and gradients share inputs; they do not count as independent checks.

## Tables and checks

- `coverage.csv` counts nonpositive moment-derived densities and directional temperatures on `common` at all three sites. Four ion parallel temperatures were nonpositive; no density was nonpositive. No clipping, masking or repairs. `runs.csv` retains [E0 block flags](../e0/floor.py) for drift and insufficient sampling. In the 184 new matched runs at the separatrix, 32 ion particle series and 33 ion thermal series triggered drift flags; none triggered the sampling flag. Short, evolving windows need not describe equilibrium.
- `profiles.csv` contains the gradients, ratios and low modes. `summary.csv` reports NT/PT means and medians, paired differences and sign counts. `loo_min/max` span mean differences after omitting one (κ, |δ|) group at a time, not confidence bounds. Power-specific rows use only `common`.
- `joint.csv` counts all four signs of (Δ particle, Δ energy) plus ties; `both_outward` requires all four levels positive and `strict` additionally requires Δ particle > 0 and Δ energy < 0. `sum` compares **ion particles** with combined thermal flux. `budget.csv` uses the exact midpoint split of ΔC, then adds ΔQ. Never add these terms to the drift decomposition.
- [channel_control.py](channel_control.py) checks all 3,480 site-windows against archived flux fields and independent weighted covariances. `checks.json` records maximum relative RMS before averaging; `audit.json` bounds discrepancies in reported units after averaging. Native solver temperatures use weak division, unlike `m9_*` ratios of cell averages. The distinction changed eight ion Q signs among the 552 new site observations on `common`, but no ion Γ or F signs. The primary metric uses native temperatures throughout. A direct DFT checks the low band. All 24 earlier terminal low-band contrasts reproduce with the sign reversed.
- `drifts.csv`: repeat the particle split above for thermal transport by replacing density with u. `N_*` and `F_*` are particle and energy terms. `exb` = turbulent + flow; `full` = exb + gradB. `stored_*` uses the independent E0 flux fields.
- `mirror.csv`, `mirror-summary.csv`: post-hoc check using moment ratios on **both** rings in the 12 original pairs with full fields cached. The z derivative is centered; y uses the native one-sided endpoint stencil. Index 8 matches the original moment reduction. `overlap` intersects each pair's available terminal ages (60–176 frames); `mean` averages ring **fluxes** before subtracting or testing signs. Neither is a surface integral.
- [channel_scan.py](channel_scan.py), `scan.csv`: post-hoc check for monotonicity. For each κ use the last ≤200 slots common to **all** available powers and signed triangularities in the final revision. This gives 200, 200, 164, 114, 98, 166, 161 and 200 frames for κ = 1.1…1.8 respectively. `rho`, `H`, `G`, `low_rho` and `low_G` average snapshot values; `Gammai`, `Fi` average the archived signed fluxes. The [plot](../results/E10/channels/plot.py) uses matched signs only. Compare endpoints only where both exist, and use the same 20 complete scans for all eight shape means. No fitted curve or missing-shape interpolation.
