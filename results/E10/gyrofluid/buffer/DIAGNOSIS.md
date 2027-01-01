# Secondary diagnostics · after the first progress logs

The logs showed that the measured-slope continuations reached all
three comparisons and some subsequently stopped. No rejected arrays,
probe gains or phase vectors had been inspected. This analysis does
not change [the decision criteria](PLAN.md).

## What failed next?

For every refusal, distinguish loss of a positive incoming density,
radial line or cell feasibility, conversion roundoff, and failures away
from x0. Repeat [the G/V feasibility audit](../inner/FAILURES.md) on
the entire raw inner proposal. Keep even the cells after the first
refusal in the scan, not in the ledger of attempted corrections.
Check the actual B map independently on the raw cells, recording
any machine-dependent rejection. For a finite state at a rejected
cell, compare Gauss and vertex positivity to both arithmetic and
Jacobian-weighted cell totals. Report which species and how many
points fail. A diagnostic witness cannot advance the accepted clock.

## Is matching the mode enough?

At every shared measured-slope endpoint, show the target share,
amplitude gain, unshifted signed cosine, complex coherence and angle to
Gkeyll. Recompute target-mode similarity to the old model **directly**:
the difference of two kinetic cosines is not a mutual cosine. Include
the full fluctuation and the unchanged initial pattern as controls.
Do not shift either wave or reinterpret an invalid sample as physical.

For cold k4 at frame 3 compare the matched perturbation's complex
spatial pattern p with the observed unforced pattern b, without any
rotation of the spatial grid. Fit the best single complex coefficient
$c=(p^*b)/(p^*p)$; report the descriptive fraction of k4 power in the
projection, $|p^* b|^2/(\|p\|^2\|b\|^2)$. This equals squared
coherence and is insensitive to the binormal phase. Report it only
for resolved waves. A close match does not establish how the wave
was initially excited. Conversely, another input direction may
excite the same k at a different rate. Show whether the actual
spatial power sits in x0–1 or at the parallel ends z0,15.
