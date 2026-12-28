# E10-C8-X2 · Interim electron response

## Through +14 µs · 28 December 2026, 17:07 CET

**No common interval yet where adding the pressure term helped both shapes.** Over the seven adjacent intervals, it lowered pooled phase loss versus the evolving E×B difference in 2/7 NT intervals (targets +10 and +14 µs) and 1/7 PT intervals (+12 µs). At +10→12 µs the loss changed by +66.1% NT and −26.4% PT; at +12→14 µs by −16.3% NT and +1.8% PT. These are correlated intervals, not a significance test. The primary +18…32 µs window is still ahead.

| Net at +14 µs | Gradient retained | Alignment with initial contrast | Observed RMS | Repeat RMS | Evolving E + P RMS | Signed mean, observed vs predicted |
|---|---:|---:|---:|---:|---:|---:|
| Negative δ | 34.5% | 0.741 | 4.59° | 0.334° | 12.35° | −0.76° vs −11.85° |
| Positive δ | 43.4% | 0.986 | 7.50° | 0.526° | 17.28° | +4.23° vs −15.63° |

The PT pressure-gradient contrast still closely resembles its initial spatial pattern, but the predicted signed mean phase difference still points the wrong way. NT alignment is weakening. Net phase separation is about 14× the unchanged-repeat gap on both shapes. This measures a response to the whole kinetic edit, not pressure alone.

Same eight trajectories and [methods](METHOD.md) as below. Verified 64 observations and 130 objects. Independent replay reproduced 704 loss sums within 3.7 × 10⁻¹³ relative error. All earlier measurements reproduced unchanged.

## Through +10 µs · 28 December 2026, 16:41 CET

First five common intervals available when asked. Eight trajectories: two shapes × (electron ±5%, unchanged A0/A1). No ion edits or late observations in this snapshot. No panel decision, change to [plan](PLAN.md) or fit.

The two electron edits produce distinct density phases. **The half-electron term makes the early prediction worse on both shapes.** The problem is not just that the initial gradient weakens. Using the measured gradient and electric drift at the start of each interval still gives the wrong pattern of phase changes.

## Adjacent intervals

At +2 µs the component aligned with the prescribed response is **3.54% NT, 3.72% PT** with the new H100 controls. [X1](../x1/README.md) measured 3.81% and 3.52% with historical L40S controls. New observed phase separation is 0.370° and 1.438° RMS, against predictions of 3.166° and 5.282°.

For the [prespecified early window](METHOD.md), pool the three adjacent intervals ending at +4, +6 and +8 µs. E predicts the difference in mean E×B drift. P adds half the difference in electron pressure drift. Loss measures the mismatch between predicted and observed **differences** in density rotation, not absolute wave propagation. Zero predicts identical rotations in the two arms.

| Shape | Observed RMS | Repeat RMS | Loss, zero | Loss, E | Loss, E + P | Change vs E | Projection of residual on P |
|---|---:|---:|---:|---:|---:|---:|---:|
| Negative δ | 0.732° | 0.048° | 0.006751 | 0.082484 | 0.120553 | +46.2% | −8.9% |
| Positive δ | 3.696° | 0.139° | 0.032823 | 0.040956 | 0.059836 | +46.1% | +5.3% |

Adding P increases early loss separately for each of modes 3, 4 and 5 in both shapes. Even E alone loses to zero. The next interval, +8→10 µs, is mixed: P reduces loss by 0.8% in NT and raises it by 20.3% in PT. That interval alone cannot characterize the +10…16 µs window.

## Net change from frame 505 to +10 µs

| Shape | Gradient retained | Alignment with initial gradient contrast | Observed phase RMS | Repeat RMS | Predicted RMS, initial drifts | Predicted RMS, evolving drifts |
|---|---:|---:|---:|---:|---:|---:|
| Negative δ | 32.7% | 0.911 | 2.23° | 0.152° | 16.32° | 9.34° |
| Positive δ | 42.3% | 0.990 | 5.84° | 0.360° | 23.98° | 14.27° |

Retention compares norms of the targeted gradient difference. Alignment is its cosine with the initial difference. The evolving prediction sums E + P along each arm's measured path. **In PT the weighted mean signed separation is +3.17° versus −12.78° predicted** (E +0.18°, P −12.96°). The two arms have not broadly decorrelated: the weighted mean cosine of net phase separation is 0.999 NT and 0.995 PT.

One initial state per shape. Repeat gaps measure sensitivity of identical restarts, not statistical uncertainty. Neither early disagreement nor a small single-interval gain settles the +18…32 µs test. Kinetic side effects, transient electric feedback and numerical sensitivity remain possible.

## Checks

Read 48 native observations, their log prefixes, runtime and gate from the private `e10/c8-x2-01/panel/` prefix. Matched all 98 object ETags and live host SHA-256 digests. Replayed accepted clocks and RK counts, checked starts and boundary traces. Applied the [frozen scoring functions](../../../../e10/c8_x2_response.py) to this prefix only. [Independent DG stencils and direct harmonics](../../../../e10/c8_x2_verify.py) reproduced 512 circular loss sums within 3.7 × 10⁻¹³ relative error. No missing observations filled. Final inventory, physical placement replay and both-wave decisions require the complete panel.
