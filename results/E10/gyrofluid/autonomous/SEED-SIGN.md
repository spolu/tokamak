# Signed prediction for the kinetic geometry test

Freeze before the [first-step Gkeyll comparison](KINETIC-PLAN.md).
A change in amplitude alone cannot tell us which term a stencil perturbs.
Here is a **signed**, no-fit prediction computed from the eight initial
fluid moments and static geometry. It need not match if other terms dominate.

For a rotation at fixed x,z the derivative at the periodic endpoints has
a tangential excess η = 1 − cos(0.01 × 2π / (3 Ny)). Discard the much
smaller radial component. This scales the y tangent and Jacobian by
(1 + η) without changing the physical face area or normal. With a fixed
physical field and distribution, the Gkeyll numerical drift coefficient
at the seam is therefore **smaller** by η to first order. At zero initial
potential take only magnetic drift, integrate over velocities and use
the normalized [fluid notation](METHOD.md):

$$d_s(x,z)=\frac{c_s\eta}{J\Delta y}\,\sigma_s
\left[C^y\, 2(H-P)+G^y P\right].$$

The predicted density time derivative divided by n₀ has **+d** on
the last cell y=23 (smaller outgoing flux) and **−d** on the first
cell y=0 (smaller incoming flux). Compare d to half of last minus first
density changes, normalized by each accepted dt, in base minus centred.
Use all 576 x,z sites equally. Publish uncentred cosine, signed amplitude
ratio (inner product divided by predicted squared norm), and relative
L2 error of the raw prediction, including wrong signs. Both species
and both shapes; never choose a sign or amplitude after observing the
outcome. Strong agreement means cosine >0.9 and ratio between 0.5 and 2
for **all four**. Also report the leading y slope independently of the
means. No such prediction for later times or turbulent transport.

This approximation uses cell-centred metrics, not face quadrature, ignores
finite RK evolution of φ and f, and treats drift velocities as exact apart
from the y scale. It does not impose a disturbance or measure a growth
eigenvalue. A good fit would identify the injection pattern of the initial
seed, not the subsequent mode selection.
