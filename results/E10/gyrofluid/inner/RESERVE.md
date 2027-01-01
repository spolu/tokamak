# Post hoc diagnostic · reserve and representation

After examining all eight V refusals. Each logged a roundtrip failure
at an ion vertex. Each reported vertex had a small negative *incoming*
density despite positive Gauss densities. At those sites, the analytic
projection in binary64 sometimes fails or changes sign under algebraically
equivalent transforms. No evidence yet that the energy reserve is large
relative to rounding a corrected density. No follow-up time integration.

1. Reconstruct the frozen V rule with 60 and 90 decimal digits from
   the raw binary64 state and geometry. Keep the 42 bisections. At
   each reported vertex compute the exact decrement in density needed
   to lose parallel pressure holding m,H,P fixed. Compare it with the
   scale of one unit roundoff times the absolute Gauss contributions
   to the vertex density. This is a conditioning scale, not a forward
   error bound. Check high precision after rounding the Gauss data
   alone to binary64. This is a sensitivity test, not the unrecorded
   internal state on the original CPU.
2. Try one additional *static* interior witness. On each affected
   radial pair take a fraction 2⁻⁴⁰ of the distance from the analytic
   repair toward a line-interior state. Flatten only the lesser density
   by a common additive change and use uniform velocity and specific
   energies per species. Same charge and conserved line totals. This
   fraction is about 8,000 unit roundoffs, independent of physical
   units. Test all x0 cells of all eight V refusals, checking two
   extrapolations, weighted sums, Gauss states, and actual additional
   displacement. Not tuning, not a change to any solver or gate.
3. Locate fluctuation power in the cold runs. The observed dominant
   model k4 differs from the observed Gkeyll k11 NT and k7 PT.
   Compare spatial concentration before the first x0 action and at
   the last V saves. Use the existing exact clocks, unchanged cell
   weights and all nonzero modes. Do not infer the physical cause
   of a peak from its location.
