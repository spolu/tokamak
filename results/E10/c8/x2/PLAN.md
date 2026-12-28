# E10-C8-X2 · Does the pressure response take time?

**Freeze before X2 initialization.** [X1](../x1/README.md) found a small electron response in the predicted direction but strongly rejected the predicted size after one interval. Test whether the signed response develops as turbulence readjusts, the gradient contrast relaxes or the trajectories decorrelate. The observational rule need not describe an intervention. No refit, new geometry, additional training, sealed cases or solver optimization.

## Twelve continuous runs

Use the original parallel connection, validation states 00225 (NT) and 00253 (PT), κ=1.8, δ=±0.60, 0.5 MW. Start from full frame-505 native kinetic files. X1 saved diagnostics, not restart distributions at 506. Each shape gets the four [X0](../x0/README.md) electron/ion ±5% pressure-gradient overlays E±, I± and two new byte-identical unchanged repeats A0/A1. The repeated first interval is part of each new continuous trajectory, not a separate job. Record all 17 native clocks 505…521 (nominal 0…32 µs), without resets, teacher forcing or resampling. Retain every point and interval. A partial set cannot support a panel decision.

One Paris H100 SXM 8×80 GB host, single-rank processes, no GPU replacement. Use the same verified stock SM90 Gkeyll library, revision 6362e2a19fa5, toolchain, kinetic inputs and options as X1. Restore the 16-target E3 loop in the observation driver with X1's source diagnostics and zero-step exit. Require the original E3 driver text to match the archived reference. No modified kernels. Signed controls must not share an evolving state or source history.

| Device ordinal | First wave | Second wave |
|---|---|---|
| 0 | NT E− | NT I+ |
| 1 | NT E+ | NT I− |
| 2 | NT A0 | PT I− |
| 3 | NT A1 | PT I+ |
| 4 | PT E+ | — |
| 5 | PT E− | — |
| 6 | PT A0 | — |
| 7 | PT A1 | — |

The first NT electron pair reverses X1's ordinal assignment. Within each species the sign order reverses across shapes; within each shape it reverses across species. Hardware IDs differ from X1; this is not a same-device crossover. Use the same devices for preflight and evolution. Allow the second wave when lanes 0–3 have returned verified endpoints, even if 4–7 are still finishing. Do not mix more than one live solver per physical GPU.

## Checks and execution bounds

- Verify original and rebuilt MPI digests, original geometry, options, clock arrays, all runtime members, native device IDs and live process placement. All 12 zero-update preflights must pass and be durably acknowledged **before any updates**. Each new evolving process must pass its own start checks again before advancement. Retain the [X1 gates](../x1/PLAN.md) unchanged on the edited arms. On A0/A1 check all eight moments within 10⁻⁶ of the archived unchanged starts; the same field, drift, boundary, positive mean density and within-shape source tests apply. Check the original closed-face potential trace at every observation. No artificial source reset after startup. Report all nonpositive point samples.
- Use the exact archived clock differences. Verify all accepted steps, cap decisions and RK attempts. Require off-host readback of every observation and clock prefix before continuing. Record any failure. No automatic replay of submitted solver branches. Controls and interventions have the same diagnostic treatment.
- One GPU host for up to 9 h 30 min including startup and shutdown margin, independent external stop guardian, local and guest watchdogs. **€310 total cap**, including contingency. No paid waiting for capacity. Require stock, project, authorization, price and ownership checks. Verify storage independently before deleting all dedicated resources and temporary watchdog access. No public raw fields or private identifiers.

## Measurements and decisions

Reuse [X1's conventions](../x1/METHOD.md). For each 2×2 block of native x,z cells inside x=4…7, z=2…13 and each positive mode k=3,4,5 on the 24-point periodic y ring, form common-density coefficients Z. For each adjacent interval j=1…16, let C = Z(end) conj Z(start). The measured phase contrast a is arg(C₊ conj C₋), the repeat gap r is arg(C_A0 conj C_A1), and the fixed-for-comparison weight is √(|C_A0| |C_A1|) for that site, mode and interval. Use principal angles, no unwrapping. Apply the same construction to net rotation from 505 to each target as a separate diagnostic. Include +2, +4, +8, +16 and +32 µs explicitly.

1. **Replication at +2 µs.** Repeat X1 with new H100 controls. Score the unchanged prescribed X0 phase contrast against zero and reversal on each shape and species. Also reproduce using X1's original weights for a direct comparison. Report both repeat gaps, signed projection, RMS and fixed-amplitude and directional decisions, not a new calibration.
2. **Primary delayed response.** At the start of each adjacent interval compute the mean E×B drift E and signed perpendicular pressure drift S from each branch's own instantaneous native observations. Do not use the endpoint to predict the interval. Use the [D definitions](../diamagnetic/METHOD.md) and average native velocities on x,z blocks. Let F = −2πk Δt/Ly, e = F(E₊−E₋) and p = F γₛ(Sₛ₊−Sₛ₋), with γₑ=0.5 for electron edits, γᵢ=−0.6854928432463464 for ion edits. Compare e+p against e, e−p and zero. These are conditional one-step predictions given the evolved states, not an autonomous forecast from 505.
3. Pool circular losses Σw[1−cos(a−prediction)] within each shape and species. Predeclare windows j=1, 2–4, 5–8 and **9–16** (targets +18…32 µs). Report every interval, each mode and pooled k=3–5. For the late window call the fixed response supported only if e+p beats both e and e−p on **both** shapes, measured separation RMS exceeds 5× the matched repeat gap, and the pressure prediction RMS exceeds 5× the identically calculated A0–A1 pressure prediction RMS on both shapes. Flag direction separately using positive weighted projection of wrapped a−e on p and lower loss than e−p, with the same repeat conditions. Call it a delayed recovery only if the corresponding fixed-size test failed at j=1 and passes late. Intermediate windows are descriptive, not alternative success criteria. Report unresolved support or zero denominators explicitly. These thresholds are controls, not significance tests.
4. **Context.** Report signed mean, RMS, repeat gaps, sign counts, projection, loss ratios, gradient retention and alignment with the initial contrast, density amplitude, E×B, potential, pressure changes in both species, compensating shoulders, source diagnostics and midpoint vs A. Track whether the two density patterns still resemble one another and the repeat controls via weighted cosine of their net separation. Compare net rotation both with initial velocity contrast held constant and with the integrated path of measured start-of-interval drift differences. Report per-mode sign reversals. Large net decorrelation, collapsed drive, electric feedback, source transients, higher-moment differences and adaptive-step divergence can obscure an underlying response. Neither a late gain nor a failure alone identifies its cause. No timestep or mesh convergence inference.
