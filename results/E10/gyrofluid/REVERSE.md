# E10 · Can neural output teach us a gyrofluid correction?

**Two coefficients inferred from 764 synthetic cases recover the direction
of ion heat in 16/16 Gkeyll validation runs.** A separate dynamical fit on
neural trajectories gives a useful two-frame correction even in the
particle continuity equation. Neither result requires the network during
evaluation. Both require observed plasma fields, not just machine settings.

These are **post hoc transfer checks** after the [primary motion](README.md)
and [heat tests](HEAT.md). The functional forms were explored using Gkeyll
and the atlas. Only the numerical coefficients below come exclusively
from neural output. No neural retraining, new simulations or sealed
measurements. The neural model itself learned from 220 Gkeyll cases.

## 1 · Learn from the finer grid, not the original points

Remove **all** 256 original coordinates from the 1,020-point Deep XL MSE
map, including the validation, test and unavailable coordinates. Keep
191 new geometries × four powers. For each of these 764 autonomous cold
starts use its own predicted mean profiles, particle flux and conductive
ion heat in the last 200 µs at 2 ms. Use ordinary least squares with no
intercept. No neural failures or reversed gradients removed.

With the [two-cell notation](HEAT.md), Δ = first open cell minus
second open cell, define $X=e\Gamma n_e\Delta T_i/\Delta n_e$ and
$Y=e\Gamma T_i$. The fitted equation from the 764 neural cases is

$$
\widehat Q_i = 0.872 X - 0.0188 Y.
$$

**Transfer the coefficients, not the profiles.** Insert Gkeyll's n, T
and Γ from the same window and compare to its ion heat. All rows below
score the same 16 final validation windows.

| Coefficients from | X | Y | Signs | MAE (kW/m²) |
|---|---:|---:|---:|---:|
| Neural 764, no offset allowed | 1.017 | 0 | 11/16 | 1.027 |
| Neural 764, both terms | .872 | −.0188 | **16/16** | **.672** |
| Neural 764, preceding window | .834 | −.0188 | 16/16 | .679 |
| Neural 220, matched ages | .840 | −.0118 | 14/16 | .802 |
| Gkeyll 220, matched ages | .948 | −.0233 | 16/16 | .596 |
| Original rounded Gkeyll rule | 1 | −.0250 | 16/16 | .570 |

The added term reduced validation MAE by **35%** vs refitting just the
gradient term. The 764-case fit also got 203/220 signs on the matched
training panel, .630 MAE; on the preceding validation window, 15/16,
.645 MAE. These cases are correlated. The neural 220-vs-764 comparison
changes geometry **and** age; it does not isolate a benefit from finer
spacing. The two neural time windows share trajectories.

[Coefficient transfer table](transfer-heat.csv) · [Local gradients and heat](dense.png)

**Do not sell this as a better shape-to-heat predictor.** A shape-only
linear fit also got 16/16 signs and a nearest-shape estimate had .433
MAE. The interest is that a surrogate with too much inward heat still
contains a relation that transfers back to the solver. The correction
moves the sign boundary from zero to a small positive temperature slope;
its magnitude varies across data sources. It remains a same-window law.

## 2 · Learn the time step from neural trajectories

The atlas does not contain time-resolved fields. Use a separate set of
stored **warm** Deep XL MSE trajectories. The network starts with eight
real observations, then runs without resets. Divide into the two validation
shape groups. Fit the [co-moving equations](METHOD.md) on predictions only
for both signs and all powers of one group. Test against the **Gkeyll**
trajectory of the other group, then swap. Neither the seed observations
nor any measured targets enter the fit. Use only consecutive triples of
neural predictions. Do not mix neural and native frames in a derivative.

| Ion density · validation | Instantaneous | With aligned history | Wins | Original pilot fit with history |
|---|---:|---:|---:|---:|
| Fluctuations, closed | .247 | **.196** | 16/16 | .182 |
| Fluctuations, open | .503 | **.449** | 16/16 | .450 |
| Profile, closed | .795 | **.631** | 15/16 | .619 |
| Profile, open | .602 | **.532** | 15/16 | .526 |

Numbers are median next-step **squared errors divided by persistence**.
With second-order spatial differences, aligned history again won in
16/16 for fluctuations and 15/16 for profiles in each region.

For closed-line fluctuations the two neural fits on (current residual,
previous co-moving change, previous residual) yielded (.735, −.283, −.280)
and (.603, −.314, −.176), compared to (.714, −.299, −.267) from eight
actual pilot simulations. Even the **signs** of the corrections agree.
This motivates transporting the previous change and rate into the current
frame instead of simply appending an instantaneous heat flux. It does
not distinguish kinetic memory from a time-discretization correction.

[All components](transfer.csv) · [Per-run errors and coefficients](transfer-motion.csv) ·
[Code](../../../e1/gyrofluid/transfer.py). From the [reproduction environment](METHOD.md):

```sh
python -m gyrofluid.transfer "$PRIVATE" "$OUT/gram" "$OUT/reverse"
```

[Hoffmann et al. · Gkeyll TCV scan](https://doi.org/10.5281/zenodo.20146930) ·
[Reference paper](https://doi.org/10.1088/1741-4326/ae4eff).
