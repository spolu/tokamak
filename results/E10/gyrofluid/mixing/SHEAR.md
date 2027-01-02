# Post hoc · which drift converts the face pattern into an electron load?

The continuous-node diagnostic found a large mean binormal advection contribution from a density pattern with zero assembled charge at the first face. Decompose that measured operator action algebraically, with no new evolution.

At each z Gauss layer take the y-even part of the density and write it in the two radial cells as mᵢ + sᵢ ξ, ξ = ±1 at the Gauss sites. Let the mean binormal velocity there be vᵢ + bᵢ ξ. A direct density lift depends on the jump

    D = m₀ − m₁ + √3 (s₀ + s₁).

Test the product of drift and that density lift against the radial node-1 hat. Each test contains the hat value times the signed lift weight times the drift at that Gauss site. Its sum over four radial sites is

    V = v₀ − v₁ + (2/√3) (b₀ + b₁).

This is not the difference between extrapolated velocity traces: the product with the hat is quadratic. The assembled y derivative is proportional to V D / (T W⁻¹ T*), using the notation of [the projection](VISIBLE.md). A shared uniform drift cannot create this signal. The opposite mean velocity and common velocity slope can. The y-odd density does not enter the assembled y volume because the mean drift is even on y Gauss pairs. Apply the z hat weights, the factor (exp(−2πi·11/24) − 1)/(4 Δy) and sum over adjacent layers. This gives a 17-node electron load, not a potential.

Split V D into four products. Recover their accepted integrals directly from the even-to-even derivative in the recorded response matrices, **not** by multiplying time averages. Compare the sum with the independent y-odd-output reconstruction in [the load analysis](LOAD.md). Report real and imaginary projections on the total load change for each trajectory and on X−P and M−P. Also split by time bin with the same full-interval denominator. Large terms can cancel. This identifies how a pattern couples to the field equation, not where the pattern came from.
