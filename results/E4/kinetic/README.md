# E4-C · Does a kinetic snapshot improve the next forecast?

**Yes, by a small amount.** At +2 µs, a reduced electron–ion velocity snapshot lowered error in **16/16 simulations** versus history alone (−2.59%) and versus third moments (−1.79%). Adding the snapshot **on top of** third moments lowered error by **1.40%** (15/16). No contrast reached the [preregistered 5% threshold](PLAN.md#decision-and-follow-up). By +8 µs the kinetic-only arm tied history alone to within 0.03% and trailed third moments. **Do not advance to recurrent compression on this evidence.**

[Plan](PLAN.md) · [Decision table](screening.csv) · [Per-run scores](cases.csv) · [Fields](fields.csv) · [Groups](groups.csv) · [Transport and stability](PHYSICS.md)

[![Reset error changes by simulation and propagation through the common model](effect.png)](effect.png)

## Matched forecasts

Each arm sees eight consecutive nine-field frames, geometry and prescribed controls. Only the last observed frame can carry extra data: four native third moments (M3), two 12 × 8 velocity grids, or both. Each arm predicts the next nine fields **once**. The same frozen dense [C8 XL](../../E5/startup/README.md) predicts from +4 µs onward. No later M3, velocity snapshot or solver state enters the forecast.

| Arm · extras at the origin | Full train reset | Validation reset +2 µs | Four-step mean | +8 µs | Optimizer GPUh |
|---|---:|---:|---:|---:|---:|
| N · None | .003175 | .004227 | .008891 | .015246 | 8.242 |
| M · M3 | .003209 | .004193 | **.008841** | **.015108** | 8.242 |
| K · Kinetic | **.003156** | **.004118** | .008852 | .015242 | 8.519 |
| MK · Both | .003171 | .004134 | .008903 | .015312 | 8.555 |

All four fits reached 80,000 updates (640k targets). Each attained its lowest full reset error at that final checkpoint. Training minimized per-field relative L2; the table reports **standardized MSE** with equal simulation weights. Full training: 34,697 resets across 220 runs. Validation: 2,424 resets and 2,411 four-step origins across the same 16 runs. The +2 µs point in the right plot uses the smaller four-step panel. Sparse reset persistence: .160809. [Best vs terminal](terminal.csv) · [All eight full scans](progress.csv) · [Matched changes](matched.csv)

| First arm vs second | Reset at 560k | Reset at 640k | Wins | κ=1.2 / κ=1.8 | Four-step mean | +8 µs |
|---|---:|---:|---:|---:|---:|---:|
| **MK vs M** | −1.21% | **−1.40%** | **15/16** | −2.37% / −0.46% | +0.70% | +1.35% |
| K vs N | −1.07% | −2.59% | 16/16 | −3.26% / −1.95% | −0.44% | −0.03% |
| K vs M | −1.50% | −1.79% | 16/16 | −2.92% / −0.70% | +0.12% | +0.88% |
| M vs N | +0.44% | −0.81% | 13/16 | −0.35% / −1.26% | −0.56% | −0.90% |

Changes use the ratio of run means minus one; negative favors the first arm. Wins count lower terminal reset MSE. All three kinetic contrasts met the win, elongation and previous-checkpoint conditions, but missed the magnitude cutoff. M vs N also changed direction.

- **Overlap with M3.** The reset interaction `(MK − M) − (K − N)` was **+0.00005061 MSE**. The kinetic gain shrank from 0.00010950 without M3 to 0.00005890 with M3. That is less than additive, not a decomposition of physical information.
- **Fields.** K vs N and MK vs M improved the mean of every field. The first parallel electron velocity moment (`elc_M1`) supplied 57.5% and 76.5% of the respective absolute improvements. Excluding that field, the other eight together improved 4.07% and 1.24%. Potential supplied 72.1% of M's gain over N.
- **Geometry and power.** MK vs M improved 1.04% at negative and 1.76% at positive triangularity; K vs N improved 1.86% and 3.32%. Both improved at every power. MK vs M gained 0.88%, 1.32%, 1.20% and 1.81% at 0.1, 0.5, 1 and 5 MW. Each power averages four simulations. Elongation and absolute triangularity vary together.

## Does the gain last?

At +4 µs, MK's advantage over M fell to 0.10%; at +6 µs MK trailed by 1.12%. K's advantage over N fell to 0.70% at +4 µs and essentially zero at +6 µs. The large +8 µs K–N reversal at 320k targets **did not persist**: −18.06% at 240k, +49.93% at 320k, +1.66% at 400k, −0.03% at 640k. Electron M1 supplied 94.5% of the 320k gap. These checkpoints share training draws and validation cases; they are not independent replications.

[![Full validation error over training, including the temporary 320k spike](progress.png)](progress.png)

**Warm particle transport improved, but the physical checks failed.** Adding kinetics reduced warm radial particle-flux error in 11/16 pairs both with and without M3. Yet every warm trajectory exceeded the grid limit for nonpositive parallel electron temperature. From a cold start, 21 of 64 final windows had less than 1% of the reference flux in magnitude and 27 exceeded twice the reference. No arm reproduced the heating response. [Physics report](PHYSICS.md) · [Flux by simulation](flux.png)

## Scope and reproducibility

This measures the effect of one reduced snapshot under one training recipe and one frozen continuation. The kinetic input contains cell averages with the phase-space Jacobian, not the full DG state. The fits allocate equal capacity but activate different input columns. A small gain does not establish closure, irreducible error or kinetic causality. One seed (17), validation only. No sealed tests, no recurrent kinetic model, no simulation-speedup claim.

**Completed 28 December 2026; verified 29 December.** One eight-H100 node, two GPUs per fit, physical batch eight. Total optimizer time 33.56 GPUh. Estimated worker and watchdog leases **€142.42** against a €450 campaign cap, not an invoice or ongoing storage cost. Verified deletion of dedicated instances, disks, IPs, security groups and temporary watchdog access. Private archive `e4/kinetic-01/`: 1,029 objects, 40,996,745,917 bytes. Verified the inventory, 862 smaller artifacts, 32 recovery links, all four terminal checkpoint bodies and 64 warm trajectory files. Cold results use the archived metrics and validity records, not another download of the cold fields.

[Deployment](https://github.com/spolu/tokamak/commit/ef7aa862be7e480dbcdd4e73d56a856ef30e78c1) · [Training and replay](../../../e1/e4_kinetic.py) · [Forecast reducer](compare.py) · [Endpoint reducer](endpoint.py) · [Checks](../../../e1/tests/test_e4_kinetic_endpoint.py). From `e1/`, with authorized copies of the verified evidence, warm fields, E0 receipts and terminal ledger, use two new output directories:

```sh
export PYTHONPATH=..:.
uv run --locked --with matplotlib==3.11.2 python -m results.E4.kinetic.compare EVIDENCE CURVES 80000
uv run --locked --with matplotlib==3.11.2 python -m results.E4.kinetic.endpoint --source EVIDENCE FIELDS RECEIPTS LEDGER --dest ENDPOINTS
```

Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific review only.
