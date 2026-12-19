# E1 · What goes into a forecast?

[![The TCV-like tokamak boundary, its field-aligned mesh, nine cell averages and a four-frame forecast](training-data.png)](training-data.png)

The neural operator sees **the confined edge and the scrape-off layer**, not the hot central core. It predicts one number per field **per spatial cell**, not the values at mesh vertices. This is a limited, TCV-like plasma in a Gkeyll simulation, not a reconstruction of the physical machine.

## Reading the cutaway

- **Radial x:** 36 cells across 12 cm in the simulation's radial coordinate. The thick line is the last closed flux surface. Twelve cells lie inside it (green, −4 to 0 cm); 24 lie outside (orange, 0 to +8 cm), where magnetic field lines intersect the limiter. The mapped physical spacing varies over the shaped cross-section.
- **Binormal y:** 24 periodic cells over 18.43 cm in **coordinate space**. At a fixed radius and poloidal angle, the input deck maps this interval to 120° of toroidal angle: `|Δφ| = (q₀/r₀) Δy = 2π/3`. It is not an 18 cm arc around the machine. The cutaway opening is illustrative, not the simulated sector.
- **Along the field z:** 16 cells spanning one poloidal turn, −π to π. A field line winds toroidally as it follows this coordinate. The inner region uses twist-and-shift end conditions; open field lines meet the limiter. The drawing shows the Miller surfaces of a training geometry (κ = 1.7, δ = +0.60), projected onto a poloidal section.

The reference paper quotes 32 radial cells. The [input deck](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/tcv_miller_scan_input.c), [verified exports](../E0/train32.md) and [E1 loader](../../e1/forecast/data.py) give **36**. The deck's `mapc2p` uses z as the poloidal argument of `R_rtheta` and `Z_rtheta`, not a uniform toroidal angle.

## Why the simulator does not need three independent sectors

[![One periodic sector at the outer midplane and its winding over the magnetic surface](toroidal-domain.png)](toroidal-domain.png)

The **24 y cells** cover 120° at a fixed x and z. When a disturbance exits one periodic side, it enters the other. The fluctuating fields can vary within the sector, but a full 360° reconstruction would contain three identical copies. The equilibrium's symmetry alone does not force the turbulence to repeat. This is a modeling assumption that excludes, for example, toroidal modes 1 and 2. A trained model cannot recover those missing modes from these targets.

The **16 z cells** cover a full 360° around the **small** D-shaped cross-section. Follow the dark green line upward in the right panel, wrapping from the right edge to the left. At the last closed surface, one poloidal circuit advances 2.6 turns in toroidal angle (the safety factor q). The field line therefore reaches a different toroidal position, not its starting point. Inside the last closed surface, Gkeyll reconnects the parallel ends with a radius-dependent shift in y. Outside it, field lines instead hit the limiter. The diagram is for one radius; the winding rate changes with x.

[Diagram code](toroidal_domain.py) · [Coordinate map and parallel shifts](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/tcv_miller_scan_input.c#L1055-L1150)

## One example, from disk to prediction

1. Take consecutive frames from **one run**. Each contains the native density, signed parallel particle flux, parallel second velocity moment and perpendicular second velocity moment for both electrons and deuterium ions, plus one electrostatic potential. The second moments are not temperatures. The original 5D distributions do not enter this model.
2. Standardize each channel using [training-only statistics](../E0/train32-scales.json). A four-frame history is `[4, 9, 36, 24, 16]`: **497,664 dynamic values**. Each 2 × 2 × 2 patch contains 72 numbers; each frame becomes 18 × 12 × 8 = 1,728 tokens of width 192.
3. Add positions, 11 fixed geometry channels (Jacobian, magnetic field magnitude, three covariant field-direction components and six inverse-metric components), plus κ, δ and prescribed power. Predict all **124,416** dynamic values at the next saved time, about 2 µs later. The H=1 objective covers all cells and fields.
4. For a free forecast, append that prediction and drop the oldest frame. Never feed in the observed target. [Model](../../e1/forecast/model.py) · [Window sampling and feedback](../../e1/forecast/panels.py)

**Training set:** 32 runs across eight shapes and four power levels, 27,126 saved states. The [matched context scan](short-context.md) samples from 26,102 origins with 32 prior frames available, even when showing the model only the last four. The ordinary eight-frame panel has 26,870 origins. Neither includes the 16 validation runs.

## Render

From `e1/`:

```sh
uv run --locked --with matplotlib==3.11.2 python ../results/E1/training_data.py
uv run --locked --with matplotlib==3.11.2 python ../results/E1/toroidal_domain.py
# Optional, with the verified pilot already staged in .private/inputs:
uv run --locked --with matplotlib==3.11.2 python ../results/E1/training_example.py
```

The [schematic](training_data.py) uses the model contract and analytic input-deck geometry, not field images. The [private view](training_example.py) reads only training run `00222`: frames 417–420 and target 421. This window occurs in the seed-17 context-4 fit. It shows the ninth parallel cell (index 8, 0°–22.5°), adjacent to the outboard midplane, not an interpolation to z = 0. The temporal strip shows electron M1 on one shared scale. The nine maps show physical values before standardization, with no clipping or smoothing. Output: `e1/.private/figures/training-example.png`; do not commit it.

Source: Antoine C. D. Hoffmann et al., [Gkeyll TCV Miller scan](https://doi.org/10.5281/zenodo.20146930) · [reference paper](https://arxiv.org/abs/2605.01117) · [requested citation](https://doi.org/10.1088/1741-4326/ae4eff). See [usage terms](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/SCANDATA.md). Scientific, non-commercial use; approval and co-authorship for publication or presentation have not been established.
