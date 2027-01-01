# Why a potential jump can amplify density

[Experiment](PLAN.md) · [Frozen-state calculation](TENDENCY.md) · [Independent check](JUMP.md)

**At the same plasma state, a single-valued radial potential changes
k4 from growth to decay in both shapes.** This is an instantaneous
diagnostic. It does not say how a trajectory evolves after the change.

![The signed number-flux contributions to k4 growth on two fixed states](rate.png)

## Hold both signed states fixed

Use the [previous signed probes](../buffer/README.md) at the first saved
clock (NT 2.0021 µs, PT 2.0016 µs). For each pair evaluate all seven
operators on exactly the same two archived states. No step, pressure
repair, measured Gkeyll field or fitted phase enters this calculation.
Each column projects the electron number rate onto the signed density
mode, divided by its squared norm. Units: change in log amplitude per µs.
Positive means growth. These are not energy rates.

| Shape | Field rule | Electric drift | Of which: jump | Parallel streaming + magnetic drift | Flux penalty | Net |
|---|---|---:|---:|---:|---:|---:|
| NT | C · original | +7.254 | +6.924 | −2.744 | −2.042 | **+2.468** |
| NT | N · shared nodes | +0.391 | 0 | −2.744 | −2.032 | **−4.385** |
| PT | C · original | +4.515 | +4.352 | −1.545 | −1.436 | **+1.533** |
| PT | N · shared nodes | +0.215 | 0 | −1.545 | −1.436 | **−2.767** |

Primary seed and timestep. The net includes boundary losses and sources.
The jump part belongs **inside** the electric drift column. Streaming
and magnetic contributions agree by construction because the plasma
connection and state did not change. The penalty uses the actual local
wave speed, which can change with the field.

For C, the jump part accounts for **95.45% NT and 96.39% PT of the
signed electric contribution** to k4. It exceeds the total growth rate
because other terms oppose it. In contrast the jump contributes only
+0.018/µs to k11 in NT and +0.019/µs to k7 in PT. The net rates for
those two modes go from −0.679 to −0.698/µs and −0.009 to −0.029/µs
under C → N. No claim follows about growth in Gkeyll.

Two controls show why the sign of the net rate alone is ambiguous:

- **T · straight plasma flux, unchanged field.** The jump still drives
  k4. The numerical penalty becomes much more negative: −11.35/µs NT
  and −7.43/µs PT. T changes which plasma cells exchange material.
- **R · reverse the field overwrite only.** The jump moves to the
  upper plane. Its projected drive rises to +21.79/µs NT and +11.32/µs
  PT. The upper cell layer now contributes +20.93 and +10.92/µs to
  total k4 growth. This uses states developed under C; it is **not**
  the response of a plasma evolved under R.

## From a shared radial node to a binormal flux

A potential vertex belongs to two neighboring radial cells. The plane
solve gives one donor value there. C then shifts that value by each
cell's **own center shift**. For a harmonic with $\theta=2\pi k/24$,
linear interpolation by $s=d+f$ multiplies the complex amplitude by

$$H_k(s)=e^{i\theta d}\left[(1-f)+f e^{i\theta}\right].$$

Thus at vertex i, the difference between the two receiving copies is

$$[\phi]_i=\{H_k[s(i-1/2)]-H_k[s(i+1/2)]\}\phi_{\rm donor,i}.$$

R uses the opposite shift. N instead uses $s(i)$ on both sides. This
removes the discontinuity, but also changes the shared phase and smoothing.
To isolate just the discontinuity at a fixed state, split the two traces
into their mean and equal, opposite half-jumps. Extend those half-jumps
into their cells with the original trilinear basis. Denote the resulting
field by $\phi_J$. Only the central electric number flux is linear in
this field at fixed density. The split is a diagnostic convention, not a
unique decomposition of the dynamics.

The main contribution is **binormal**. The radial slope within each
cell enters the binormal electric flux as
$n_e(E_z\partial_x\phi_J-E_x\partial_z\phi_J)$, where E is a fixed
magnetic geometry coefficient. The solver differentiates the two local
polynomials, not the missing jump between them. The binormal fluxes
then converge or diverge. For C:

| Contribution to signed k4 log rate (/µs) | NT | PT |
|---|---:|---:|
| Binormal flux via radial derivative | +6.956 | +4.498 |
| Binormal flux via parallel derivative | +0.050 | +0.028 |
| Radial and parallel fluxes of the jump part | −0.082 | −0.174 |
| Total jump part | **+6.924** | **+4.352** |

The y-mean electron density multiplying the odd jump field already
recovers the binormal projection to within 10⁻¹³/µs on these tiny
perturbations. This contribution does not require nonlinear mixing of
two large waves. It still depends on the state and its phase.

The C++ split recovers the full signed projection within 9 × 10⁻⁸/µs.
An independent real-space plane solve, direct corner differentiation,
centered face fluxes and trigonometric projection recover the binormal
jump term within 7.4 × 10⁻⁷/µs. The maximum spread in net rate across
primary, half-amplitude and half-step controls is 0.0013/µs over the
28 shape–mode–operator combinations. All three are deterministic checks.

[All 84 rates](tendency.csv) · [Binormal details](jump.csv) · [C++ flux split](../../../../e1/gyrofluid/twist/tendency.cpp) · [Direct check](../../../../e1/gyrofluid/twist/jump.py)
