# E10 · Gkeyll’s radial upwinding feeds the wave too

On the observed Gkeyll trajectory, **the first radial upwind term added 20.26% of the increase in k11 electron-density power** from 8 to 10 µs. The projected four-moment solver P got the sign right over the interval (+16.83%) but wrong at entry. The largest initial discrepancies in two density slopes come from **different faces**: one radial, the other at the shifted ends of the closed field line.

**The strict matched test remains unresolved.** The two cold GPU runs differed before instrumentation. Their final k11 patterns have signed cosine 0.9999991, but their adaptive clocks and nine-field packets are not identical. The measurements below describe the observed path, not a proven unchanged stock trajectory or the effect of deleting a kinetic term. [Controls and checks](CHECKS.md) · [Frozen plan](PLAN.md) · [Decision](decision.csv)

## What the actual kinetic flux did

One inspected NT training case, `00194`, κ 1.7, δ −0.60, 1 MW per species. Two H100s ran the [original startup](../autonomous/STARTUP.md) from cold initial conditions. Only the observed role recorded derivatives after frame 4. No physics change, restart, imposed wave, timestep change or retry. P is the [earlier fluid run](../mixing/README.md), initialized with the earlier replay's nonzero modes and adjusted zonal slopes. P did not start cold here.

At each velocity cell and quadrature site let `u = |α|` be the native absolute radial speed and `d = (Jf_left − Jf_right)/2`. Average over the 24 binormal cells **before velocity integration**. The first face between x0 and x1 contributes a central flux plus the upwind term `u d`. Its three parts are `mean(u) d`, `u′ mean(d)` and `u′ d′`. P instead uses one fluid speed times a density jump.

The denominator is the **increase in each trajectory’s own squared k11 norm**, J-weighted at all eight Gauss sites in the two innermost rings and all 16 parallel cells. This is neither thermal energy nor the whole-grid amplitude gain. Test each rate against its actual stage before integration. Positive entries feed this harmonic; other terms can offset them.

| First radial jump | Gkeyll electron | P electron, fine | Gkeyll ion | Gkeyll ion − electron |
|---|---:|---:|---:|---:|
| Mean speed × jump | −4.33% | −2.24% | −3.84% | −4.51% |
| Speed variation × mean jump | **+24.98%** | **+19.52%** | +8.94% | +31.82% |
| Product of fluctuations | −0.40% | −0.44% | −0.11% | −0.50% |
| **Net upwind term** | **+20.26%** | **+16.83%** | **+4.98%** | **+26.81%** |

The mean-speed term opposed electron growth in **10/10** time bins. Speed variation acting on the background more than offset it in **10/10**. The net contribution fell from 32.5% of the first bin’s own increase to 17.6% of the last bin’s. The last bin alone accounts for 63.6% of the interval's growth. The background term exceeds the planned +10% threshold on this path. This does not rescue the exact-control gate.

The central flux and jump play different roles. The full first face contributes +11.69 times the net increase, including +11.49 central and +0.20 upwind. The radial volume contributes −5.93. All radial terms together give +5.87, binormal −4.58 and parallel −0.29. Large signed contributions cancel; they are not independent causal percentages. The direct shared face also cancels against the continuous radial field test, including for ion-minus-electron density. Its effect on density power is not a direct potential source.

![First-face split and signed directional balances](balance.png)

[Actions](actions.csv) · [Ten bins](bins.csv) · [P at both timesteps](projection.csv) · [Directional balance](directions.csv) · [Continuous loads](continuous.csv)

## The fluid starts by losing a slope that Gkeyll amplifies

At the first accepted stage, the fractional rate of the two-ring electron **squared** norm was **+4.61/µs in Gkeyll versus −1.09/µs in P**. Of the 5.70/µs gap, 4.63 comes from the first radial face: 3.00 central, 1.64 jump (rounded separately). Gkeyll's jump alone adds +1.603/µs, with +1.808 from the background term against −0.205 from mean speed. P's jump gives −0.033/µs: +0.622 against −0.654. The integrated signs conceal this initial difference.

Use the k11 coefficients in the two rings to track two patterns. **A** is the common radial slope `(x₀ + x₁)/√2`; **B** is the opposite mixed radial–binormal slope `(xy₀ − xy₁)/√2`. Each has 16 complex values along the field. At the first bin boundary, near 8.2 µs, A grew to **1.57×** in Gkeyll but fell to **0.47×** in P. B reached 1.56× versus 1.07×. The signed A–B cosine stayed between −0.840 and −0.833 in the kinetic samples. P went from −0.834 to +0.325.

| Electron k11, entry → frame 5 | Gkeyll observed | Gkeyll stock | P, fine |
|---|---:|---:|---:|
| Whole-grid cell-mean amplitude gain | 147.56× | 147.67× | 100.39× |
| A gain | 136.95× | 137.11× | 23.32× |
| B gain | 143.02× | 143.05× | 13.42× |
| Joint A,B gain | 138.96× | 139.07× | 20.63× |
| Final binormal-slope power on facing traces | 96.73% | 96.74% | 50.32% |
| Final share of whole cell-mean power at x0 | 53.73% | 53.73% | 23.42% |
| Peak radial cell | x0 | x0 | x1 |

P's whole-wave signed cosine against observed Gkeyll is 0.714, below holding the observed entry wave fixed (0.928). The phase of Gkeyll relative to P is −31.31°. The joint relative error is 95.61%. Ion-minus-electron density also misses: joint gain 29.21× instead of 139.05×, relative error 89.73%. Charge is not voltage. Both fluid timesteps give the same qualitative result.

![Time-resolved slope amplitudes, facing concentration and radial partition](growth.png)

[Trajectories](history.csv) · [Kinetic gains](waves.csv) · [Locations](location.csv) · [Fluid comparisons](fluid_wave.csv) · [Fluid locations](fluid_location.csv) · [First-stage split](onset.csv) · [Earlier P rates](../mixing/instant.csv)

## Two distinct errors at entry · post hoc

The starting two-ring density waves differ by 0.28% in the P-weighted norm. Their **derivatives** differ by 228% of the observed derivative norm. These are different states, clocks, geometries and operators. The following accounting locates the discrepancy without assigning a unique cause.

![Contributions to the initial growth-rate difference for each slope](entry.png)

- **A: first radial face.** The rate of squared A is +4.79/µs in Gkeyll and −9.50/µs in P. The first face contributes +11.91/µs of the +14.29/µs difference. Its central part contributes +7.39 and upwinding +4.52. The large first-face and radial-volume terms nearly cancel in both solvers. Changing the jump term alone would miss the larger central discrepancy.
- **B: parallel end faces.** The rate of squared B is +4.42/µs versus +2.08/µs. The first radial face contributes only +0.001/µs of the gap. In contrast, the two shifted end faces give −0.273/µs in Gkeyll versus −2.616/µs in P. The other 15 parallel interfaces give −0.912 versus −0.902. In P, the end-face penalty alone gives −2.406/µs. The kinetic parallel split into central and upwind flux was **not** measured.
- **The end-cell result survives a face-level check.** z0 and z15 contain 99.76% of the squared complex B-derivative discrepancy. Separating the two external faces from the interior faces of those same cells leaves only 4.94% of the original discrepancy **in norm** after subtracting their contribution difference. Testing both derivatives against either starting B gives an end-face rate gap of +2.34/µs. These are closed-line connections, not material walls.

An arbitrary direct correction to the first radial flux cannot span 35.83% of the squared initial density-derivative difference in P’s J norm. This is a fixed-state geometric statement, not a limit on later evolution. The [electrostatic projection](../projected/README.md) changed the field connection, not how the fluid transports plasma between parallel ends.

**Next test:** isolate the parallel end-face transport rule while retaining radial transfer and the projected electrostatic map. Check the B derivative and k4 before judging growth. The evidence does not justify removing upwinding, fitting a single speed multiplier or claiming a physical instability from this near-Nyquist training example.

[Entry method](ENTRY.md) · [Derivative errors](entry.csv) · [Signed rates](entry_rates.csv) · [Fluid end-face terms](end_faces.csv) · [Checks and limits](CHECKS.md) · [Reproduction and dataset credit](REPRODUCE.md)
