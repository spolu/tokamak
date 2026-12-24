# E5 · Training progress

**24 December 2026 · All three fits finished training.** At similar training cost, **XXL 1.6M beats XL 3.2M** on reset, four-step mean and +8 µs error. Doubling XL’s training budget improves all three metrics in every validation simulation. This is a forecast comparison, not a physical ranking. None of the three endpoints passes the whole-grid screen. [All three physics endpoints](endpoints/README.md) · [1.6M physics](physics/README.md) · [Physics across checkpoints](grid/README.md)

| Final validation · train220 scale | Reset +2 µs | Four-step mean | +8 µs | Training GPU-hours |
|---|---:|---:|---:|---:|
| XL 1.6M | 0.003386 | 0.009808 | 0.018243 | 14.39 |
| XL 3.2M | 0.002941 | 0.008453 | 0.015870 | 28.80 |
| XXL 1.6M | **0.002887** | **0.008028** | **0.014851** | 28.06 |

[Aggregate CSV](progress.csv) · [Plot](progress.png) · [Training vs validation](#training-vs-validation) · [Against XL 400k and 1M](#against-the-original-xl-schedules) · [Launch checks](launch.md) · [Plan](PLAN.md)

## XL 3.2M · checkpoint recovery and hardware change

At 07:59 CET on 24 December, systemd stopped and restarted the training service during an unattended OS upgrade. The service had consumed its one-use access file, so the restart failed before it could launch another fit. The controller stopped the node and released its IP. This was not a model early stop. All 638,000 logged updates (2.552M targets) passed sequence, learning-rate and finiteness checks. We read back the last saved checkpoint at **630,000 updates (2.52M targets)** and verified its SHA-256.

At **08:21 CET**, after explicit approval and verification of the original 3,340 stored objects, staged data and packed cache, we resumed only XL 3.2M on the same node and GPU pair. The continuation restores the model, AdamW, scheduler, sampler and both ranks’ RNG states. Before advancing past the interruption it checks loss, gradient norm and learning rate for exact agreement on each of the 8,000 updates since the checkpoint. Replayed updates do not count twice toward the target budget. The two finished fits remain unchanged.

All 8,000 updates matched exactly. At **2.64M targets**, we verified the 660,000-update checkpoint off-host and switched the same instance and disk from eight H100 SXMs to two. The other six GPUs had been idle. Both DDP ranks kept their local batch of two, moving from physical GPUs 2–3 to 0–1. All 500 reference updates after the checkpoint matched exactly on the new pair before training advanced. The node rate fell from €25.3308 to €6.6198 per hour.

| Full validation | Reset +2 µs | Four-step mean | +8 µs | Training GPU-hours |
|---|---:|---:|---:|---:|
| 1.6M | 0.004069 | 0.013592 | 0.026512 | 14.42 |
| 1.8M | 0.004100 | 0.014878 | 0.029644 | 16.23 |
| 2M | 0.003711 | 0.013327 | 0.027121 | 18.03 |
| 2.2M | 0.003484 | 0.011133 | 0.021492 | 19.83 |
| 2.4M | 0.003294 | 0.010397 | 0.020220 | 21.63 |
| 2.6M | 0.003144 | 0.009808 | 0.019100 | 23.43 |
| 2.8M | 0.003121 | 0.010967 | 0.022512 | 25.22 |
| 3M | 0.002957 | 0.008496 | 0.015928 | 27.01 |
| **3.2M** | **0.002941** | **0.008453** | **0.015870** | 28.80 |

At **1.8M**, reset error rose 0.76% from the midpoint, four-step mean rose 9.5% and +8 µs error rose 11.8%. The +8 µs error increased in 13/16 runs. Electron M1 accounted for 89.0% of the net increase across fields. The early-stop rule did not trigger.

At **2M**, the long XL schedule reached its lowest reset and four-step errors so far. Relative to 1.8M, reset fell 9.5% (16/16 runs improved), four-step mean fell 10.4% (15/16) and +8 µs fell 8.5% (14/16). The +8 µs error remains 2.3% above this schedule’s midpoint. The completed XL 1.6M still beats this intermediate checkpoint on all three measures in all 16 runs.

At **2.2M**, the long XL set new lows on all three full scores for this schedule. Relative to 2M, reset fell 6.1% (16/16 runs improved), four-step mean fell 16.5% (15/16) and +8 µs fell 20.8% (15/16). Electron M1 accounted for 88.8% of the net +8 µs improvement. Compared with the completed XL 1.6M, the long XL still has 2.9% higher reset error, 13.5% higher four-step mean and 17.8% higher +8 µs error.

The **2.32M fixed monitor** scored 0.003538 / 0.010366 / 0.019867. Its +8 µs error spiked to 0.030059 at 2.28M before dropping to 9.6% below the 2.2M monitor.

At **2.4M**, the long XL beat the completed XL 1.6M on full reset error for the first time: **2.7% lower**, with wins in 15/16 runs. Four-step mean remained 6.0% higher (5/16 wins) and +8 µs error 10.8% higher (3/16 wins). XXL 1.6M still beat this checkpoint on every metric in every run. The long XL used 21.63 training GPU-hours versus 14.39 for the shorter XL and 28.06 for XXL.

The **2.52M fixed monitor** scored 0.003337 / 0.009881 / 0.018979. Against the shorter XL's final monitor, the four-step and +8 µs gaps narrowed to 0.5% and 3.4%. These are monitor comparisons, not full-panel results. At **2.6M**, long XL beats the completed XL 1.6M on reset by 7.1% (16/16 runs). The four-step means are within 0.004% of each other and the fourth-step error remains 4.7% higher. The 2.64M fixed monitor is 0.003291 / 0.009324 / 0.017800.

At **2.8M**, reset improved another **0.74%** in aggregate, but the four-step mean rose **11.8%** and +8 µs error rose **17.9%**. Reset improved in 15/16 cases while +8 µs worsened in 15/16. Electron M1 accounts for 92.1% of the net +8 µs increase. The long XL beats the completed XL 1.6M by 7.8% on reset, but trails by 23.4% at +8 µs. XXL 1.6M still wins on all three metrics in all 16 cases. The 2.84M fixed monitor is 0.003163 / 0.009677 / 0.019452.

At **3M**, long XL beats the completed XL 1.6M on all three metrics in **all 16 runs** for the first time. Versus 2.8M, reset fell 5.3%, four-step mean fell 22.5% and +8 µs fell 29.2%, also improving in every case. Electron M1 accounts for 89.8% of the net +8 µs gain. At comparable training cost (27.01 vs 28.06 GPU-hours), long XL still trails XXL 1.6M by 2.4%, 5.8% and 7.2%, with 0, 0 and 1 wins out of 16.

At **3.2M**, long XL lowers reset error by **13.1%**, four-step mean by **13.8%** and +8 µs error by **13.0%** versus the shorter XL. Most of the gain came before the final 200k targets, which cut the three errors by just 0.52%, 0.51% and 0.36%. Long XL finishes 1.9%, 5.3% and 6.9% above XXL 1.6M, winning 1/16, 3/16 and 3/16 runs respectively. GPU-hours count optimizer training, not validation, physics, or repeated updates during recovery.

## Full validation · 1.6M targets

| Schedule | Reset +2 µs | Four-step mean | +8 µs | Runs beating XL 1.6M on each measure |
|---|---:|---:|---:|---:|
| XL 1.6M · final | 0.003386 | 0.009808 | 0.018243 | Reference |
| XL 3.2M · halfway | 0.004069 | 0.013592 | 0.026512 | 0 / 0 / 0 of 16 |
| XXL 1.6M · final | **0.002887** | **0.008028** | **0.014851** | 16 / 16 / 16 of 16 |

**At the same 1.6M targets, XXL reduces reset error by 14.7%, four-step mean by 18.1% and +8 µs error by 18.6%.** It used 28.06 training GPU-hours versus 14.39 for XL. Both ran all 400,000 updates and saw 180,737 of 180,783 distinct training targets. Both reached minimum full reset error at the final checkpoint. Full training reset MSE was 0.003063 for XL and 0.002491 for XXL over 173,963 origins.

The 3.2M schedule had used 14.42 training GPU-hours at 1.6M. The midpoint is not a substitute for its endpoint.

## Training vs validation

[![One-step training and validation error for original XL 400k and all three E5 schedules](train-valid.png)](train-valid.png)

**XL 3.2M finished at 800,000 updates.** The final checkpoint also minimizes full reset validation MSE. On the common train32 scale, full training MSE is **0.002575** (173,963 origins), validation **0.002942** (12,144 origins), and validation/training **1.14×**. The orange dots are the full scores. The last fixed-window estimates were 0.002562 / 0.003083 (1.20×). The two ratios use different windows.

| Full endpoint · train32 scale | Training runs | Training MSE | Validation MSE | Valid / train | Valid / same 32 training runs |
|---|---:|---:|---:|---:|---:|
| Original XL 400k | 32 | 0.003681 | 0.005610 | 1.52× | 1.52× |
| E5 XL 1.6M | 220 | 0.003063 | 0.003386 | 1.11× | 1.14× |
| E5 XL 3.2M | 220 | 0.002575 | 0.002942 | 1.14× | 1.19× |
| E5 XXL 1.6M | 220 | 0.002492 | 0.002887 | 1.16× | 1.21× |

**Doubling XL’s training budget reduced training error by 15.9% and validation error by 13.1%.** The ratio rose from 1.11× to 1.14×, but both errors fell. On the original 32 training runs alone, XL 3.2M scored 0.002473 over 26,102 origins. All three E5 fits have smaller relative gaps than the original XL even on that subset. XXL has the lowest validation error. At matched 400k exposure the original XL still leads on validation; the E5 endpoints use four or eight times as many targets. These runs differ in training data, startup coverage and learning-rate schedules.

Each curve measures one-step reset MSE, not the loss of the latest optimizer batch. Training and validation use the same scoring rule from frame 32, with equal weight per simulation and per field. All validation scores use the same 16 runs. We convert each E5 field to the original train32 units before averaging.

Lines use 16 fixed origins per run, sampled every 10k targets for original XL and every 40k for E5. Markers use all eligible origins. Original XL has paired full scores every 100k targets. E5 has full validation every 200k but full training only at the endpoint. Blank training cells mean no measurement. We never divide full validation by a training monitor.

[CSV](train-valid.csv) · [Code](train_valid.py). From `e1/`, redraw with `PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -B -m results.E5.train_valid`. To regenerate the CSV, pass `--source E5_DIR XL400_DIR` with verified private records.

## Physics results · 1.6M endpoints

[Complete report](physics/README.md) · [Flux by case](physics/cases.png) · [Startup](physics/startup.png) · [Ion temperature](physics/holes.png)

Both fits completed 16 uninterrupted cold starts from the initial frame and 16 warm starts from four observed turbulent frames. Each fit generated 12,640 cold and 1,600 warm predictions. We checked the endpoint identities, output inventories, per-case reports, validity counts and profile reductions. These physics results cover only the two 1.6M endpoints. [See the three-way report](endpoints/README.md) for long XL, including its five cold transport reversals.

### Separatrix turbulent particle flux

| Window | Gkeyll median | XL median | XXL median | E4b ≥ half | XL ≥ half | XXL ≥ half |
|---|---:|---:|---:|---:|---:|---:|
| Cold · 800–998 µs | 8.12 | 11.37 | 10.70 | 10/16 | 16/16 | 16/16 |
| Cold · final 200 µs | 8.65 | 10.08 | 10.00 | 8/16 | 15/16 | 16/16 |
| Warm · final 200 µs | 8.65 | 10.37 | 9.29 | 16/16 | 16/16 | 16/16 |

Flux in 10²⁰ m⁻² s⁻¹, at the outboard midplane, cell 12. “≥ half” compares each prediction with its own Gkeyll value, not with the panel median. It describes sustained transport, not physical eligibility. The cold windows use the same trajectory, without resets.

**At positive triangularity, both models reach half the reference flux in 8/8 final cold windows**, versus 1/8 for E4b. Across all 16 cases, median absolute final cold flux error falls from 4.96 for E4b to 2.01 for XL and 1.66 for XXL. But XXL overshoots in 13/16 runs, with a median predicted/reference ratio of 1.12. Near 1 ms that ratio is 1.25 for XXL and 1.49 for XL. Changes in training data and schedule are confounded across campaigns.

### Physical checks

**All 32 warm runs and all 32 complete cold trajectories exceed at least one whole-grid limit.** In every warm run the fraction of nonpositive parallel electron temperatures at positive density exceeds the train220 tolerance (0.1131%). Across the 16 warm runs, 89.9% of those violations in XL and 98.7% in XXL lie in the outer six radial cells. None lie in the inner 12. One warm run per fit also fails the three-site midplane check.

Separately, XXL meets **21/21** warm fluctuation-power tolerances and XL meets **19/21**, missing electron temperature at the separatrix and in the SOL. Median time to electron-density fluctuation correlation below 0.5 is 23 µs for XXL and 22 µs for XL. Neither fit qualifies for signed-transport ranking.

### Ion-temperature hole

At κ = 1.8, δ = +0.60, the resolved **0.1 MW** warm-window rebound is +7.94 eV in Gkeyll, +7.99 in XL and +12.68 in XXL. Both are hits under the [fixed sign test](PLAN.md#mandatory-ion-temperature-hole-test). Starting instead from frame zero, XXL also records a hit in the final window (+10.59 eV); XL is inconclusive (+9.61 eV). At **1 MW**, Gkeyll's +13.07 eV final rebound has drift, so neither the warm predictions (+10.68 / +15.54 eV) nor the cold ones (+5.92 / +11.28 eV) count as hits.

Across all 16 warm cases, median absolute rebound errors are 3.53 eV for XL and 3.98 eV for XXL, worse than repeating the four input frames (3.11 eV) or using the preceding Gkeyll window (2.67 eV). The warm classifications are inconclusive in 12/16 and 13/16 cases respectively. One resolved hit does not establish general skill.

## Full validation · 1.4M targets

| Schedule | Reset +2 µs | Four-step mean | +8 µs | Runs beating XL 1.6M on each measure |
|---|---:|---:|---:|---:|
| XL 1.6M | 0.003521 | 0.010283 | 0.019115 | Reference |
| XL 3.2M | 0.004408 | 0.014871 | 0.028923 | 0 / 0 / 0 of 16 |
| XXL 1.6M | **0.003032** | **0.008731** | **0.016339** | 16 / 16 / 16 of 16 |

At equal exposure, XXL reduces reset error by **13.9%**, four-step mean by **15.1%** and +8 µs error by **14.5%** versus XL 1.6M. XXL used 24.55 training GPU-hours versus 12.59 for XL 1.6M. Both improved on all three measures in every run since 1.2M. The longer XL schedule has used 12.62 GPU-hours and 43.75% of its target budget.

**1.48M fixed monitor:** XXL still leads on all three measures (0.003095 / 0.008422 / 0.015830).

## Full validation · 1.2M targets

| Schedule | Reset +2 µs | Four-step mean | +8 µs | Runs beating XL 1.6M on each measure |
|---|---:|---:|---:|---:|
| XL 1.6M | 0.003838 | 0.011940 | 0.022764 | Reference |
| XL 3.2M | 0.004748 | 0.015768 | 0.030303 | 0 / 0 / 2 of 16 |
| XXL 1.6M | **0.003335** | **0.010332** | **0.019961** | 16 / 15 / 15 of 16 |

**The 1M error spike subsided.** Every fit improved on all three metrics in every validation run. At +8 µs the reductions since 1M were 49.5% for XL 1.6M, 57.7% for XL 3.2M and 45.6% for XXL. All three are also below their 800k errors.

Compared with the matched E5 XL 1.6M schedule, XXL lowers reset error by **13.1%**, four-step mean by **13.5%** and +8 µs error by **12.3%**. Training cost to this point was 21.04 GPU-hours for XXL and 10.79 for XL 1.6M. The longer XL schedule has used 10.82 GPU-hours and 37.5% of its target budget.

**1.28M fixed monitor:** XXL still leads on all three metrics, at 0.003320 / 0.009533 / 0.018087.

## Full validation · 1M targets

| Schedule | Reset +2 µs | Four-step mean | +8 µs | Runs beating XL 1.6M on each measure |
|---|---:|---:|---:|---:|
| XL 1.6M | 0.004709 | 0.021161 | 0.045036 | Reference |
| XL 3.2M | 0.006178 | 0.033311 | 0.071609 | 0 / 0 / 0 of 16 |
| XXL 1.6M | **0.004193** | **0.017610** | **0.036688** | 16 / 15 / 15 of 16 |

At 1M, XXL reduces reset error by **10.9%**, four-step mean by **16.8%** and +8 µs error by **18.5%** versus E5 XL 1.6M. XXL used 17.53 training GPU-hours versus 8.99 for XL 1.6M.

**All three showed a rollout error spike at 1M.** Compared with 800k, full +8 µs error rose 41.7% for XL 1.6M, 88.3% for XL 3.2M and 24.9% for XXL. Reset improved for both shorter schedules. The long XL had its first reset increase; no fit met the three-check early-stop rule.

The **1.08M fixed monitor** shows lower +8 µs error than the 1M monitor for all three: 0.027801, 0.037501 and 0.024105 respectively. This smaller sample preceded the recovery confirmed at 1.2M.

## Full validation · 800k targets

| Schedule | Reset +2 µs | Four-step mean | +8 µs | Runs beating XL 1.6M on each measure |
|---|---:|---:|---:|---:|
| XL 1.6M | 0.004933 | 0.016499 | 0.031773 | Reference |
| XL 3.2M | 0.005569 | 0.019554 | 0.038026 | 0 / 0 / 1 of 16 |
| XXL 1.6M | **0.004536** | **0.015207** | **0.029371** | 16 / 14 / 14 of 16 |

XXL’s +8 µs error fell **47.6%** from 600k to 800k, improving in all 16 runs. Compared with XL 1.6M at 800k, XXL reduces reset error by 8.0%, four-step mean by 7.8% and +8 µs error by 7.6%. It used 14.02 training GPU-hours versus 7.19 for XL 1.6M. The two shorter schedules are halfway through their budgets; the long XL is one quarter through.

**880k fixed monitor:** XXL beats XL 1.6M in all 16 runs on each measure. Its scores are 0.004345 / 0.013728 / 0.026927.

## Full validation · 600k targets

| Schedule | Reset +2 µs | Four-step mean | +8 µs | Runs beating XL 1.6M on each measure |
|---|---:|---:|---:|---:|
| XL 1.6M | 0.006076 | **0.022043** | **0.043194** | Reference |
| XL 3.2M | 0.006791 | 0.026203 | 0.052191 | 0 / 0 / 0 of 16 |
| XXL 1.6M | **0.005879** | 0.026890 | 0.056063 | 14 / 0 / 0 of 16 |

XXL reduces reset MSE 3.2% versus XL 1.6M, but its +8 µs error is 29.8% higher. The advantage reverses by the second free step: XXL beats XL 1.6M in 14, 3, 0 and 0 runs at +2, +4, +6 and +8 µs. Electron M1 accounts for 92.8% of the net +8 µs difference. This is an error decomposition, not an explanation of the cause.

**680k fixed monitor:** the rollout gap narrowed. At +8 µs, XL 1.6M scored 0.031231 and XXL 0.032422, with eight wins each. The monitor samples 256 origins per metric.

## Full validation · 400k targets

| Schedule | Reset +2 µs | Four-step mean | +8 µs | Runs beating XL 1.6M on each measure |
|---|---:|---:|---:|---:|
| XL 1.6M | 0.007104 | 0.027334 | 0.053215 | Reference |
| XL 3.2M | 0.007806 | 0.030267 | 0.057672 | 0 / 3 / 4 of 16 |
| XXL 1.6M | **0.006756** | **0.025917** | **0.050475** | 16 / 12 / 11 of 16 |

At matched exposure, XXL lowers reset error **4.9%**, four-step mean **5.2%** and +8 µs error **5.1%** versus XL 1.6M. Its +8 µs error fell 37.4% since 200k, versus 24.0% for XL 1.6M. XXL used 6.99 training GPU-hours versus 3.59 for XL 1.6M, excluding evaluation and publication.

400k represents 25% of both short schedules but only 12.5% of the long XL schedule. Their learning rates differ.

## Full validation · 200k targets

| Schedule | Reset +2 µs | Four-step mean | +8 µs | Runs beating XL 1.6M on each measure |
|---|---:|---:|---:|---:|
| XL 1.6M | **0.009832** | **0.036802** | **0.069987** | Reference |
| XL 3.2M | 0.010280 | 0.038635 | 0.072648 | 1 / 5 / 6 of 16 |
| XXL 1.6M | 0.010080 | 0.041558 | 0.080662 | 6 / 1 / 1 of 16 |

All three beat reset persistence (0.160778) in each validation run and on each field averaged over runs. XL 1.6M reduces reset error by **93.9%**. At the same sample count, XXL is 2.5% higher on reset but 15.3% higher at +8 µs.

![Validation errors by training exposure, with full checks marked by dots](progress.png)

Each full score uses 12,144 reset and 12,096 four-step origins. Compute MSE over cells and origins within each simulation, then weight all 16 runs and nine fields equally. The last column counts strictly lower run-level error at matched exposure. The four-step forecast receives no new observations between leads.

Lines use fixed monitors with only 256 origins per metric; dots use full validation. Only full reset scores enter checkpoint selection. The 1.6M endpoints test capacity. The two XL endpoints test training duration.

## Against the original XL schedules

![E5 compared with the original XL 400k and 1M runs on the same error scale](vs-xl.png)

At **1.6M targets**, XXL lowers reset, four-step mean and +8 µs errors by **41.5%, 42.5% and 41.6%** versus the original XL 1M endpoint. XL 1.6M lowers them by 31.4%, 29.8% and 28.3%. Both improve every metric in all 16 runs, with 60% more training targets.

| Full validation · train32 scale | Reset | Four-step mean | +8 µs |
|---|---:|---:|---:|
| Original XL 1M · final | 0.004933 | 0.013965 | 0.025428 |
| E5 XL 1.6M · final | 0.003386 | 0.009806 | 0.018238 |
| E5 XL 3.2M · halfway | 0.004069 | 0.013589 | 0.026504 |
| E5 XL 3.2M · final | 0.002942 | 0.008452 | 0.015866 |
| E5 XXL 1.6M · final | **0.002887** | **0.008027** | **0.014847** |

At **1.4M targets**, E5 XXL reduces reset, four-step mean and +8 µs errors by **38.5%, 37.5% and 35.8%** versus the original XL 1M endpoint. E5 XL 1.6M reduces the same errors by 28.6%, 26.4% and 24.9%. Both beat that reference in 16/16 runs on each measure. These are unequal training budgets, not a controlled comparison of dataset sizes.

| Full validation · train32 scale | Reset | Four-step mean | +8 µs |
|---|---:|---:|---:|
| Original XL 1M · final | 0.004933 | 0.013965 | 0.025428 |
| E5 XL 1.6M · 1.4M | 0.003521 | 0.010280 | 0.019109 |
| E5 XL 3.2M · 1.4M | 0.004409 | 0.014870 | 0.028919 |
| E5 XXL 1.6M · 1.4M | **0.003033** | **0.008729** | **0.016335** |

At **1.2M targets**, E5 XXL beats the original XL 1M endpoint in **16/16 runs on reset and four-step mean, and 15/16 at +8 µs**. Across runs, those errors fall 32.4%, 26.0% and 21.5%, respectively. E5 XL 1.6M also improves all three averages, by 22.2%, 14.5% and 10.5%. There is no original 1.2M checkpoint: this compares a later checkpoint with the completed 1M fit, not equal training exposure.

| Full validation · train32 scale | Reset | Four-step mean | +8 µs |
|---|---:|---:|---:|
| Original XL 1M · final | 0.004933 | 0.013965 | 0.025428 |
| E5 XL 1.6M · 1.2M | 0.003838 | 0.011938 | 0.022760 |
| E5 XL 3.2M · 1.2M | 0.004748 | 0.015765 | 0.030296 |
| E5 XXL 1.6M · 1.2M | **0.003335** | **0.010330** | **0.019954** |

At **1M targets**, E5 XXL cuts reset error by **15.0%** relative to the original XL 1M endpoint, but four-step mean error is **26.0% higher** and +8 µs error is **44.2% higher**. These are full evaluations at equal exposure, not equal schedule completion: the original fit finished, while E5 XXL has 600k targets remaining.

| Full validation at 1M · train32 scale | Reset | Four-step mean | +8 µs |
|---|---:|---:|---:|
| Original XL 1M · final | 0.004933 | **0.013965** | **0.025428** |
| E5 XL 1.6M | 0.004709 | 0.021152 | 0.045013 |
| E5 XL 3.2M | 0.006178 | 0.033301 | 0.071579 |
| E5 XXL 1.6M | **0.004193** | 0.017603 | 0.036671 |

At **800k targets**, E5 XXL beats the original XL 1M schedule at matched exposure by **10.7% on reset** (16/16 runs), but has 2.8% higher four-step error and 8.3% higher +8 µs error. It beats the completed XL 400k model on all three metrics, after twice as many targets.

| Full validation · train32 scale | Reset | Four-step mean | +8 µs |
|---|---:|---:|---:|
| Original XL 400k · final | 0.005610 | 0.016454 | 0.029816 |
| Original XL 1M · 800k | 0.005079 | 0.014801 | 0.027122 |
| Original XL 1M · final | 0.004933 | **0.013965** | **0.025428** |
| E5 XL 1.6M · 800k | 0.004933 | 0.016496 | 0.031768 |
| E5 XL 3.2M · 800k | 0.005569 | 0.019549 | 0.038015 |
| E5 XXL 1.6M · 800k | **0.004537** | 0.015211 | 0.029379 |

At the **880k monitor**, XXL is ahead of original XL 1M at matched exposure by 17.2% on reset, 7.8% on four-step mean and 3.9% at +8 µs. This is not a full-validation win.

At **600k targets**, the original XL 1M schedule leads the E5 fits on all three full scores. Its reset error is 0.005406 versus 0.005879 for E5 XXL. At +8 µs it scores 0.032064 versus 0.043182 for E5 XL 1.6M. The original XL 400k schedule had already ended.

At **400k sampled targets** (100k optimizer updates), E5 XXL beats the original XL 1M run at the same point by **3.8% on reset, 7.7% on four-step mean and 10.2% at +8 µs**. The original XL 400k endpoint still beats all four longer schedules at that exposure.

| Full validation at 400k targets · train32 scale | Reset | Four-step mean | +8 µs |
|---|---:|---:|---:|
| Original XL 400k · final | **0.005610** | **0.016454** | **0.029816** |
| Original XL 1M · interim | 0.007020 | 0.028075 | 0.056173 |
| E5 XL 1.6M | 0.007103 | 0.027327 | 0.053201 |
| E5 XL 3.2M | 0.007805 | 0.030258 | 0.057653 |
| E5 XXL 1.6M | 0.006755 | 0.025909 | 0.050458 |

At the **680k monitor**, E5 XXL beats original XL 1M by 8.8% on reset, while E5 XL 1.6M is 1.8% higher at +8 µs. Do not compare monitor values to full scores. The dashed lines use 10k-target intervals; E5 uses 40k. The plot starts at 40k and never extrapolates.

**Common units.** We checked identical validation exports, nine fields, history, target support and run weighting. The [original XL 400k](../E2d/double/README.md) and [XL 1M](../E2d/big/README.md) trained on 32 runs. Their scores stay in their published units. For this plot only, multiply each E5 run’s field MSE by `(σ220 / σ32)²` for that field before averaging. Mean shifts cancel in prediction minus truth. This changes neither the predictions nor official E5 scores above. Data diversity, startup coverage and learning-rate schedules differ; this comparison does not isolate a data-size effect.

[Common-scale CSV](vs-xl.csv) · [Comparison code](versus.py). To redraw from the CSV, substitute `results.E5.versus` in the command below. To regenerate the comparison CSV, pass `--source E5_DIR XL400_DIR XL1M_DIR` with the verified evidence directories.

[Rebuild](progress.py) from `e1/` with `PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -B -m results.E5.progress`. Supply `--source PRIVATE_DIR` to recompute the CSV from verified per-run reports. Step zero is in the CSV, not the plot.
