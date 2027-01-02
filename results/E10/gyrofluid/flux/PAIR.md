# Secondary question · exchange between the two cells

Post hoc. In the N budget the x0/x1 electric drive projects positively
onto **both** final k11 waves. Changing its face product increases gain
almost tenfold while leaving x1 stronger. Did the fluid get the common
part of the pair wrong, or the differential part? Do opposite signs on
a shared particle transfer explain how it can reinforce both waves?
No new simulations or changes to primary scores.

For x0 and x1 at the two original clocks, use the k11 complex density
vectors a and b over z. Report their signed cosine, coherence and phase.
Resolve the pair into (a+b)/√2 and (a−b)/√2, an orthonormal transform.
Compare the model and Gkeyll endpoints and increments in both channels.
Report power, directional agreement and each channel's fraction of the
squared complex pair error. For each RHS term group its projection into
the same two channels. For raw means, the shared interface need not
cancel exactly in their sum because the lifts divide by different
Jacobians. Compare the norm of the sum to that of the difference.

Repeat the endpoint comparison with the **fluid** quadrature weights
on both states. Evaluate the native electron density polynomial at all
eight Gauss points and compare with the fluid solution there. Average
J times density over the nodes. This second comparison is about the
weights in the fluid conservation identity, not a reconstruction of a
native Gkeyll flux. Equal and opposite lifts from any single shared face
cancel exactly in this weighted two-cell sum before compression to k11.
Changes in that sum across trials must involve changes to other fluxes
or sources. For the unweighted diagnostic also report how much a freely
chosen antisymmetric correction to the *baseline endpoint* could help
if the common component were fixed. This is a geometric lower bound on
error, not a bound for an evolving intervention.

Finally test the sign of the principal two-cell share contributions
under regrouping the ten recorded bins into 1, 2 and 5 equal consecutive
intervals, without changing the 10-bin primary convention. No arbitrary
time shift, phase fit, additional parameters or late measurements.

### After inspecting the split

Most kinetic power is in the opposite channel, but the much smaller
common channel has an almost zero signed cosine with Gkeyll in N. Does
this small term select the wrong cell? If c and d are the common and
opposite parts, the x0 fraction within the pair is exactly

$$S=1/2+\operatorname{Re}(c^*d)/(\|c\|^2+\|d\|^2).$$

Report their signed cosine and S. Replace one channel at a time by the
measured channel **in the endpoint diagnostic only**. Do not feed any
replacement to the solver. Resolve S−½ as a linear functional of the
integrated common terms at fixed final d plus the initial c term. Repeat
with c fixed and d expanded. Each equals the whole bias; they are not
two contributions to add. Unlike the subdivision test these are endpoint
identities. They do not measure separate dynamical causes.
