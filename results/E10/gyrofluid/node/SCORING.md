# Later waves · scoring conventions

Supplement to the [plan](PLAN.md), written after dispatch but before
inspecting new measurements. No changes to the panel or thresholds.

- Frame numbers are absolute. A trajectory is eligible at a save if
  the full screen passed at that and every previous save and at the
  intermediate accepted stages. Corrections are reported, not an
  automatic veto in this longer test. An action starting at update i
  first affects a save at step j when j > i. A failed stage is not
  part of the accepted budget. Report both the last save and last
  accepted step. Timestep agreement compares 1,000 / 2,000, not the
  reciprocal. A paired pass requires both timesteps.
- Compute gains within each trajectory, including the kinetic one.
  The radial contrast preserves the measured cell means. Compare the
  starting wave to the kinetic endpoint for persistence, not to the
  later model. Use the Fourier sign exp(−2πikj/24); a positive phase
  is the argument of the kinetic vector relative to the model. The
  signed cosine includes spatial pattern and phase. A positive signed
  cosine can still be worse than persistence. Keep a clean single-step
  match separate from passing every endpoint. Report C/B numerical
  replication even if the historical physical comparison was flagged.
- At cold frames 7 NT and 10 PT the comparison needs a resolved and
  dominant C. The suppression test uses the raw k4 RMS and fraction,
  not gain from a roundoff-size cold origin. A tiny N is not evidence
  for the correct instability. If the total nonzonal power is zero,
  no share is defined and the comparison is unresolved. A k4 return
  needs resolved k4 RMS and ≥50% of nonzero power. Report all available
  saves and cumulative flags, even on trajectories failing later. Count
  crossings using strict > on total nonzonal RMS, not individual modes.
- Report signed whole-pattern cosine after removing each ring's y mean.
  Locate a wave from separate x and z power marginals, summing over
  the other index; no Jacobian weighting for the density spectrum.
  Include all nonzero modes, with Nyquist counted once. Treat reported
  angles and cosines below the resolution threshold as undefined.
- Reconstruct both maps from charge at the origin, first complete save
  and successful terminal states where full coefficients exist. Use
  recorded potentials and both species' own moments in the same
  [midplane diagnostic](../atlas/REPRODUCE.md) at the other saves.
  A matched snapshot is not a time average. Never use an E0 value to
  reset the plasma or to impose a field.
