# E10 gyrofluid · transfer specification

After eight training pilots, before running the validation calculation.

**Prediction.** In both geometries and in Deep XL, mean E×B rotation followed
by a residual moment step with one prior observation should beat rotation,
history alone, instantaneous residual and a misregistered history. Test the
four main fluctuation fields (electron/ion number and magnetic-moment
density) separately, especially **ion density on closed lines**. Report
the fraction of next-change squared error left vs no change, per simulation
and then the median, and paired wins. Repeat with second instead of fourth
order spatial derivatives. Do not select by validation performance.

Primary: the three fitted terms R (current residual force × Δt), lag (previous
co-moving state change), old (previous R). Fit per region, component and score
on eight pilots, equal weight on each simulation's ratio. Rotation uses
the present binormal mean velocity at each x,z. Move older terms into the
frame at the origin first. The matched-size wrong-history test moves both
past terms by 12 y cells; this is a null only for fluctuations, not profiles.
Also test a **single rounded rule** fixed from pilot patterns,
2R/3 − (lag + old)/4 for all fields/regions without refitting. Expect it to
work better for ions than electrons. Test the nontrivial control with three
independent instantaneous coefficients for E, streaming and magnetic drift.

**Separate questions.** Do not confuse (a) moving a pattern, (b) changing
a radial profile, (c) explaining the perpendicular energy change not
proportional to density, (d) reconstructing a third moment, or (e) predicting
heat transport. Scores for (b) and (c) can fail despite (a). The profile
means integrate y and *only the 12 interior z cells*, weighted by J.
Expect weaker skill here. The thermal contrast subtracts the present
ring-mean magnetic moment per particle times the change in density.

Test whether observing the actual present perpendicular third moment in
the streaming term matters more than adding history. Four 1 MW Gkeyll
validation cases only. Compare instantaneous fits with/without this label,
with/without lag terms. Direct heat-flow residual fit compares local
temperature gradient D, Hilbert-like temperature transform H and relative
particle flow J. In the pilot, D and H together help on closed lines; J
adds more on open lines for electrons. Check transfer of that distinction.
This flux is along the field and carries perpendicular energy. It is not
the ion radial conductive heat flux in the atlas.

Use positions 2–11 (closed), 12–33 (open), z=2–13, all y, zero-based.
Use all 98 overlapping triples in each terminal 100-frame tail. No resets
into a mixed Gkeyll/neural trajectory. Neural self-prediction measures
consistency with the equations, not accuracy against Gkeyll. Include
centered two-sided diagnostics separately. None of these one-step rules
solve for potential or independently drive turbulence.

**Execution note (before aggregating validation).** The first reduction
stopped at the input check on Deep XL 00252. Neural predictions for 00252
and 00253 have 21 and 38 nonpositive ion ring means respectively, all at
(x,z)=(35,15). This corner lies outside both stencil strips. Validate
positive ring denominators throughout the two strips and keep signed
arithmetic outside them, rejecting exact zero anywhere. A test changes that
corner's density sign and checks bitwise identity in every scored channel.
No change to the fit, score support, rules, or forecasts. Do not interpret
the negative densities as physical.
