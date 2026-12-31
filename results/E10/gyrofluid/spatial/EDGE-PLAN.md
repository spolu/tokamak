# Probe a two-cell radial reconstruction

Post hoc, exploratory. Not a new holdout. Written after the initial
rate and slope ablations and inspection of the original-grid growth
origins. Before computing the following rule's modal drive or checking
the other snapshots. Same two inspected replays; no new trajectories.

At x1, the common density polynomial usually slopes down even though
its inner neighbor is lower. The measured half difference from cell
centre to outer face averages −0.154/−0.213 n₀ (NT/PT). The next
cell's mean minus this one averages −0.157/−0.211 n₀. Test the simplest
continuity rule with these two observations as motivation: assume
the x1 outer trace equals the x2 mean, then impose continuity at
the x0/x1 interface. For ring-mean density m = (nᵢ+nₑ)/2, estimate
the physical half increments independently for each z:

* h₁ = m₂ − m₁,
* h₀ = m₁ − m₀ − h₁,
* zero elsewhere.

Divide by √3 to obtain the normalized P1 coefficient. Add it only to
the x basis function of the common zonal density, leaving charge and
all y fluctuations unchanged. Not an inflow boundary or a positivity
prescription. No fit or potential input to the slope estimator.

Compare estimated versus true signed recovery of the missing
fluctuating E×B × zonal-density contribution to electron log-amplitude
rate. Use the same calculated potential (not native potential) throughout.
Report a, b and c: full background, modified background and the
modified background plus estimated slope. Score |c−a|/|a−b|, along
with central, quadratic and minmod stencils and measured x-only.
Undefined if a=b. Test whether this two-cell rule beats all three
mean-only stencils on the six original growth-mode comparisons and
reduces the median discrepancy on additional snapshots. No threshold
for very weak modes; retain all and show denominators.

Additional snapshots: NT frames 3 and 5, PT 4 and 7. Both y resolutions,
the same k11 (NT) or k7 (PT) plus k22 at double resolution. Twelve
more comparisons, not independent samples. This is snapshot arithmetic
on density and charge, not evolution from invalid origins. An improved
rate does not establish a stable time-dependent closure.
