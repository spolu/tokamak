# What rotates the common wave?

[Sixteen trajectories](README.md) · [Static tests](FIELD.md) · [Post hoc charge split](CHARGE.md) · [Verification](REPRODUCE.md)

**The mean drift acts mainly through the binormal slope of density, not its cell average.** The field solve also receives the wrong charge. Giving it the right charge nearly restores the mean velocity. Giving the advection operator the right velocity alone does not restore its action on the wave.

## 1 · What the evolving model did

Let $c=(n_0+n_1)/\sqrt{2}$ and $d=(n_0-n_1)/\sqrt{2}$ for the two k11 density waves. With $P=\|c\|^2+\|d\|^2$, the inner power share within the pair is $1/2+\operatorname{Re}(d^*c)/P$. We expand the final common wave into its starting value and integrated fluid terms, keeping the final opposite wave fixed. A term $h_c$ then contributes $\operatorname{Re}(d^*h_c)/P$ to the bias from a tie. These signed numbers can exceed one and cancel. They are **not** predictions of what removing each term would do.

| Mean binormal advection, fine step | Shared velocity | Differential velocity | Sum |
|---|---:|---:|---:|
| N · y-even flux | −0.01057 | +0.01821 | +0.00764 |
| N · y-odd flux | −0.33306 | −0.15197 | **−0.48503** |
| N · total | −0.34363 | −0.13376 | −0.47739 |
| S · y-even flux | 0 | +0.00543 | +0.00543 |
| S · y-odd flux | 0 | +0.10169 | **+0.10169** |
| S · total | 0 | +0.10712 | +0.10712 |

In N, the second-face fluctuating-field drive contributes +1.509, binormal fluctuating-field drive −1.110, mean binormal advection −0.477 and binormal jump penalty −0.147. With the seed and remaining terms the total bias is −0.262. In S the *retained* differential term changes sign. Simply subtracting N’s shared term would miss the response of the state and the projection direction. [All integrated contributions](channels.csv) · [Individual rings](terms.csv).

The [central DG stencil](START.md) explains the sensitivity to slopes. For k11 the multiplier on the y-odd flux is **13.2×** the magnitude of the multiplier on the even flux. The odd term has a negative real multiplier; the even term has a negative imaginary multiplier. At 10 µs the odd part of the mean-advection rate of the common wave has 10.60× the norm of the even part for N and 6.94× for the kinetic snapshot evaluated on this same stencil. This does not identify a kinetic flux or validate that stencil near Nyquist.

## 2 · Two different errors in the saved state

We used only the matched 8 and 10 µs snapshots. Compute the mean binormal velocity from the potential, apply the **same, unmodified fluid** advection operator to the density and compare with the result using kinetic potential and density together. This gives a reference *action* on the common and opposite waves, not the true time derivative in Gkeyll. The original kinetic moment polynomials have thermodynamic violations; these tests use no inferred temperatures and never restart those states.

![Changing charge in the field solve and changing the two inputs to the advection stencil](stencil.png)

The [frozen velocity and density swaps](stencil.csv) test complete input fields. We also [separated](FIELD.md) each density polynomial into an even part and an odd part under reversal of the local binormal coordinate. The odd part comprises y, xy, yz and xyz coefficients. Replacing it leaves every cell mean unchanged. The even part includes x, z and xz as well as the mean.

| Inputs substituted in baseline N, 10 µs | Common rate error | Common phase¹ | Opposite rate error |
|---|---:|---:|---:|
| None | 58.94% | −29.12° | 65.64% |
| Mean velocity only | 58.65% | −26.55° | 64.82% |
| Full density only | 39.74% | −3.61° | 19.73% |
| Even density only | 49.83% | −21.94° | 62.64% |
| Odd density only | 41.87% | −7.72° | 20.00% |
| Velocity + even density | 52.90% | −17.69° | 62.63% |
| **Velocity + odd density** | **9.86%** | **−4.94°** | **3.59%** |
| Fluid solve of measured charge + odd density | 10.02% | −4.96° | 4.53% |

¹ Phase of the kinetic-on-kinetic stencil relative to the indicated calculation. These are **rates**, not the endpoint phase errors of the evolving wave. Fine step shown. With velocity and odd density replaced, the coarse step gives 9.87% and 3.59%. [All crosses](swaps.csv).

At the common start, replacing velocity alone reduces common rate error from 2.34% to below 10⁻¹⁰. The k11 density slopes initially agree by construction. By 10 µs they do not. In the kinetic common wave the RMS of the y coefficient averaged over x and z nodes is 4.54 times that of the corresponding cell-mean wave, versus 1.74 in N. The signed phase discrepancy is −21.23° for that slope but −87.59° for the common cell mean. A single uniform shift cannot align both. [Slope comparison](slopes.csv).

## 3 · Why local charge repair is not enough

The mean velocity error over x0 and x1 starts at 3.15% and reaches 25.79%. At the endpoint the error in the shared velocity is 69.19%, versus 15.14% in the differential velocity. Each error uses its own kinetic norm. The smaller shared velocity is more vulnerable to cancellation: the two cell averages have opposite signs. In units of the model sound speed, the means are −0.1761 and +0.0519 in N versus −0.1499 and +0.0753 from kinetic potential. Both model means shift in the same direction. [Velocities](velocity.csv).

We passed the measured ion-minus-electron density through the unchanged fluid field solve. Error falls to **3.21%** over the two cells, 4.02% for shared velocity and 3.11% for differential velocity. The remaining discrepancy includes the approximate chart, projection and field operator. This isolates an error in the evolving charge input; it does not identify which equation created it. [Full solves](charge.csv).

We then substituted measured charge over selected cells or spatial coefficients in a **post hoc, linear field calculation**. The x2–35 rows combine the two outer bands after inspection. None of those substitutions touched the autonomous runs.

| Charge replaced at 10 µs | Both cells | Shared velocity | Differential velocity |
|---|---:|---:|---:|
| None | 25.79% | 69.19% | 15.14% |
| x0 alone | 66.89% | 168.17% | 44.22% |
| x1 alone | 80.71% | 220.55% | 45.33% |
| **x0 and x1** | 28.49% | 91.64% | **2.95%** |
| x2–35 | 37.45% | 111.82% | 15.09% |
| All cell averages only | 37.17% | 74.88% | 30.56% |
| All nonconstant coefficients only | 43.63% | 121.84% | 23.10% |
| All coefficients everywhere | **3.21%** | **4.02%** | 3.11% |

**The differential velocity is mostly local; the shared velocity is not.** Replacing both inner cells nearly fixes the difference but makes the shared error larger. Replacing only the rest also makes it larger. The two regions’ contributions partly cancel. The 2.95% local result being slightly below 3.11% does not mean the outer charge is better than Gkeyll’s. Some error cancels the fluid field approximation.

The discrete field equation shows why. After averaging over periodic y and projecting in z, each perpendicular plane obeys a radial chain. With $F_i=K_i(\phi_{i+1}-\phi_i)$, the first interior radial node satisfies $F_0-F_1=b_1$. Only x0 and x1 contribute to $b_1$. A charge edit farther away shifts both fluxes equally on that plane. It can still change their shared value through the grounded boundaries. Geometry, division by $K_i$, and the parallel derivative in the drift prevent exact cancellation in the **velocity** difference. Across both steps, charge errors outside the pair produce a velocity contribution of about 92.5% of the kinetic shared norm but only 0.61% of the kinetic differential norm. These are contribution norms, not fractions of explained error. [All source pieces](sources.csv) · [Independent check](REPRODUCE.md).

The next autonomous target is the y-odd density evolution coupled to self-consistent charge. A static substitution is not a closure, and observing this split in one early interval does not establish a general nonlocal transport law.
