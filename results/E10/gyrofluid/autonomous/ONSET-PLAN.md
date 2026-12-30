# Where does Gkeyll first depart from symmetry?

Follow-up to the [missing onset](PRIMARY.md). On 00194/00222 we saw a
short-wavelength electron-density perturbation at the **inner** radial
boundary before large fluctuations at the separatrix. Test that ordering
in Gkeyll only, before interpreting a nearly laminar fluid result as a
missing heat closure. No extra physics runs, fitting, forcing or added seed.

Freeze before checking the other four spatial spectra or power controls.
Those validation cases have been used in prior analyses; this is exploratory,
not a new blind split.

* All six benchmark references plus the other six cached training powers
  at κ = 1.7, δ = ±0.6. Use actual E0 frames 0–100; keep every revision.
  No test cases. Equal grid cells as for the original onset trace; repeat
  fractions with J weights. Do not mix temporal drift into spatial variation.
* Subtract each (x,z) ring's instantaneous y mean from nₑ, divide by
  n₀ = 2 × 10¹⁹ m⁻³. First frame with domain RMS > 10⁻⁴: report fraction
  of power at x = 0 and x = 0–1, peak x and leading binormal Fourier index.
  Count if the first two cells carry >50% of power. Repeat at 10⁻⁵ and 10⁻³.
* Compare first time above 1% of n₀ in the inner pair x = 0–1, shoulder
  x = 8–11 and first open cells x = 12–15, RMS over each strip. Keep an
  uncrossed threshold missing. Do not call ordering a measured propagation
  velocity or a source intervention. Check whether dominant early modes
  and lag recur across powers at the same two training shapes.
* At the first crossing of 10⁻⁴, also measure nᵢ and φ at that **same**
  time. φ is constrained to zero at the radial face, not the cell centre.
  The observed modes are E0 cell means, not DG or velocity-space modes.
