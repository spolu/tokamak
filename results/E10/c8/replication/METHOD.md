# E10-C8-R · Measurement and reproduction

[Report](README.md) · [Initial plan](PLAN.md) · [Additional contrasts after I](../identification/SPLIT.md) · [Rounding check](ROUNDING.md)

## Panel

[Training split](../../../../e1/forecast/e5_panel.py) only: 220 available runs. Eight calibration pilots share κ=1.7 and |δ|=0.60. The other 212 span 27 different (κ, |δ|) groups. Each group contains both signs and four powers, except four groups with one missing run each. No exclusions for missing partners. All 220 were training data for the FAFT checkpoint that originally motivated the rule. **R does not run FAFT.** The 212 did not enter the pilot drift calibration. Local receipt verification also uses metadata for the validation cases; R scores no validation or sealed trajectories.

Check the solver revision, frame IDs and physical times against both E0 indices. Require nominal 2 µs slots within 0.05 µs and the final revision over each full 200-frame window. Use terminal positions 12,22,…,192, then +1 or +2 actual observations. At +4 µs double the initial displacement; do not use intermediate states. Common-age windows end at the shortest available record **within each shape group**, not across the entire scan. Terminal and common windows can overlap or coincide; do not combine them as independent measurements.

## Native fields and the score

Follow [D’s signed velocity convention](../diamagnetic/METHOD.md). Recover electron and ion density and perpendicular second moment directly from the native extended export, potential and geometry from core. Electric drift is the binormal mean of F ∂xφ, with F=b_z/(JB). The additive drift of species s is

    S_s = mean_y(F) ∂x mean_y(p⊥s) / [q_s mean_y(n_s)]
    p⊥s = (m_s/2) M2⊥s.

Use actual signed charges, centered x differences with one-sided ends, no radial wrapping. Average x,z in adjacent pairs after computing velocities. No y-mean density floor or low-density filter. Reject nonpositive y-mean denominators. Count all nonpositive point densities and perpendicular pressures, and nonpositive y means. Keep their signed values. The last closed radial stencil uses the neighboring open cell.

The primary target is the complex spatial analytic signal of common density (nₑ+nᵢ)/2 in units of 10¹⁹ m⁻³. Average adjacent x,z cells **before** transforming all 24 y positions; set the DC coefficient to zero, double modes 1–11 and keep the Nyquist mode. Positive drift translates the signal toward increasing y via periodic Fourier interpolation, splitting Nyquist symmetrically. A velocity v corresponds to d=v Δt/(2 Δy) on the 12-point grid used by D. Translate by **2d** on the 24-point grid. Coordinates are simulation coordinates, not toroidal angles.

    L = Σ |Z_now| |Z_next| [1 − cos(arg Z_next − arg Z_predicted)].
    Skill = 1 − L(rule)/L(no motion).
    Paired gain vs B = 1 − L(rule)/L(B).

Sum the losses within each case and support **before** taking ratios. All comparison summaries use medians over runs unless otherwise marked. Group wins mean the group median gain is positive. Each group gets one vote. No independence assumption across cells, pairs, powers or overlapping histories. The two numerical criteria are >106 wins among 212 cases and >13 group wins among 27 with a positive overall median. Apply separately against both E and 1.25 E. [Group sensitivity](groups.csv) includes one-group-only and leave-one-group-out results.

## Rules and sensitivity

- E: measured mean E×B. Legacy: 1.25 E. Gain: 1.4903488184 E, from [D’s E-only modal calibration](../diamagnetic/coefficients.csv). Half: E + 0.5 Sₑ. Ion: E − 0.6854928432 Sᵢ. Spatial: E plus the [original pilot-only offset](../diamagnetic/OFFSETS.md) at each of 144 x,z positions. This last control uses neither current pressure nor a run-specific lookup. Recompute it only from the eight verified D pilot histories, never from R outcomes.
- The [fixed α sweep](sweep.csv) uses E + α Sₑ. For each panel and stratum, panel_minimum maximizes **mean** skill, equivalent to minimizing the equal-run mean of L/L(stationary). Individual_minima counts the run-by-run grid choices. Ties take the first grid point. A descriptive scan of frozen candidates, not a replacement calibration. No prediction uses future values.
- Early and late are the first 9 and last 10 terminal origins. Quiet and active split the same 19 observations by **input** closed density fluctuation strength: native spatial RMS of n−mean_y(n) divided by spatial RMS of mean_y(n), lowest 9 and highest 10 within run. This stratifies a diagnostic and is not an instability classifier.
- The spatial score combines all signal harmonics before measuring phase. Separately test signed DFT modes 1–5 using [T’s Fourier loss](../theory/METHOD.md). Velocities identical. Each mode is a number of cycles over the 120° simulated sector. Radial patch x contains native indices 2x and 2x+1, with center (2x+1−12)×10/3 mm in the simulation's radial coordinate relative to the LCFS.

## Temporal replication

The [level-versus-change test](../identification/SPLIT.md) was fixed after I’s outcomes and before any R scores. On terminal positions, repeat [I’s contrast calculation](../identification/METHOD.md) for density. Compare all 171 pairs of observations per site and the same predeclared subsets. Spatially fixed phase offsets cancel at each signed mode. These retrospective differences compare two one-step rotations, not motion over the interval between samples. If a run has zero matches, record the count and zero sums, do not form a ratio, and count no win. Report both the covered and full support. Empty comparisons cannot pass a decision.

The optional hybrid rule uses E + ½ mean_past(Sₑ) − 0.6854928432 [Sᵢ − mean_past(Sᵢ)]. For each of the 18 later samples, use the growing arithmetic mean of strictly earlier **sampled** origins. The past-only reference omits the ion change. Compare identical times. Apply the same formula everywhere. This is not a forecast made from only the last eight frames.

## Files

- [cases.csv](cases.csv): each case, region and time/intensity window. Columns after window contain spatial **loss divided by stationary loss**, lower is better. The α grid reuses E for 0 and half for 0.5.
- [phase.csv](phase.csv): skill vs stationary and half-rule gain vs each reference. Median, lo and hi describe **paired gain**, not skill. Strata by κ, signed δ and heating power exclude all eight pilots. x0–x17 denote radial patches; k1–k5 are Fourier tests. [sweep.csv](sweep.csv) uses the same keys.
- [support.csv](support.csv): nonpositive samples per window and species for density and pressure, minimum binormal mean density, RMS strata medians, the fraction of terminal +2 µs phase loss coming from closed patches for three rules (descriptive accounting), and the number of adjacent float32 differences in the redundant density check over **unique retained slots**.
- [changes.csv](changes.csv): temporal gains, always 1 − L(rule)/L(reference). [comparisons.csv](comparisons.csv) and [history.csv](history.csv) contain per-run modal loss **sums**, not ratios. A count is the number of site-times or site-pairs before summing over modes. A case-level zero in comparisons.csv with count 0 denotes no support.
- [summary.json](summary.json) gives decisions and transfer reservations, not an invoice. [verification.json](verification.json) reports maximum independent numerical discrepancies. CSV ratios are fractions, not percents.

## Reproduction

Public-only, from the repository root with the E1 Python 3.12 environment:

```sh
p=results/E10/c8/replication
e1/.venv/bin/python -B "$p/verify.py"
PYTHONPATH=e1:. e1/.venv/bin/python -B -m pytest -q -c e1/pyproject.toml e10/test_c8_scan.py
(cd e1 && uv run --locked --with matplotlib==3.11.2 python -B ../results/E10/c8/replication/plot.py)
```

[verify.py](verify.py) independently reduces public case tables, checking ratios, extrema, counts, group medians and the three decisions. It does not need the restricted input files.

For a **separately approved** full-data replay, use a fresh private D alongside the preserved E10-C8-D evidence. ROOT is the E1 private root. PANEL is the authenticated [offline index](../../../../e10/CHANNELS.md#authorized-offline-inputs-only). CACHE is the pinned [potential and geometry cache](../../../../e10/REPLICATION.md). Do not rerun an existing acquisition. Only the first command after environment setup performs anonymous HTTPS reads, with no redirects, ambient credentials, raw archives or cloud writes. It reserves bytes durably before each attempt. Total reservations across attempts cannot exceed 330 GB. Skip that command when reproducing from a completed source.

```sh
set -eu
umask 077
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
py=e1/.venv/bin/python
"$py" -B -m e10.c8_scan_inputs "$ROOT" "$PANEL" "$CACHE" "$D/source" --workers 10
"$py" -B -m e10.c8_scan "$ROOT" "$PANEL" "$CACHE" "$D"
"$py" -B -m e10.c8_scan_report "$ROOT" "$D" "$D/replication"
"$py" -B -m e10.c8_scan_check "$ROOT" "$PANEL" "$CACHE" "$D" "$D/replication"
```

Check marker identities and full payload hashes before decoding. Reuse 216 compact potential cuts and all geometry files after rechecking receipts, plus eight local extended pilot arrays. Request the missing 212 extended and four core objects separately, with the original markers, ETags, advertised digests, exact ranges and sizes. Compare all sampled native fields at three outboard midplane radii with independent archived cutouts. [Rounding note](ROUNDING.md). The scorer and verifier reread reduced records by digest. Keep inputs, phase vectors, profiles, masks, individual offsets and transfer logs private.

[Inputs](../../../../e10/c8_scan_inputs.py) · [Scoring](../../../../e10/c8_scan.py) · [Reduction](../../../../e10/c8_scan_report.py) · [Native reference](../../../../e10/c8_scan_check.py) · [Plot](plot.py)
