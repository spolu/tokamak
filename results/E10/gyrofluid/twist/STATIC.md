# E10 · Connection checks before integration

[Plan](PLAN.md) · [Measurements](static.csv) · [C++](../../../../e1/gyrofluid/twist/connection.hpp) · [Independent check](../../../../e1/gyrofluid/twist/static.py)

The 18 original [cold and signed packets](../buffer/README.md)
gave **126 clean initializations** across seven connection rules.
Each run here stopped at its origin, without an update. Maximum
initial potential difference from the corresponding archived solve:
4.33 × 10⁻¹² V. The potential is computed from charge, not prescribed.

For each shape, feed the same independent broad-band and then zonal
charge arrays to each C++ solver. Compare against real-space finite
element assembly with independent periodic interpolation. Across 28
solves, maximum relative field L2 error <9.1 × 10⁻¹⁵; peak corner
error <1.5 × 10⁻¹⁴ of the maximum free corner amplitude over the two
loads. Open-line corners and closed-line zonal traces passed. Each
flux matrix summed to one in both directions. The largest error in
an individual overlap weight was 2.85 × 10⁻¹⁴ or less.

**A numerical discontinuity moves with the receiving end.** On the
broad-band static test, the original cellwise shift produced a lower
radial jump of 2.68% (NT) and 4.77% (PT) in the same normalization.
Reversing the field overwrite gave upper jumps of 2.09% and 4.05%.
Sampling the shift at shared nodes instead removed both jumps to
roundoff. These synthetic loads do not measure actual wave growth.

The edge counts 576 and 288 are donor–receiver pairs across the
closed seam: two overlaps per donor or one straight connection.
The field and flux switches are independent. The unmodified field
and flux paths remain the defaults outside this panel.
