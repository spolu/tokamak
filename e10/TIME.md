# E10-SEP-T · Time windows in archived Gkeyll transport

[Plan](../results/E10/sep/time/PLAN.md) · [Results and tables](../results/E10/sep/time/README.md) · [Phase intervention](PHASE.md)

## Measurement

[sep_time.py](sep_time.py) revalidates the same 116 paired compact field receipts as [E10-SEP](SEP.md), exact source and cut hashes, native clocks, final revision and independent E0 sites. Take 200 common nominal slots, 2 µs per slot. Geometry-group end times run from 1,040 to 1,988 µs, maximum within-pair mismatch 0.042 µs. No interpolation, padding, clipping or sample selection by outcome. Each duration counts slots, not the elapsed time between the first and last sample centers.

Compute shell-integrated turbulent ion rates in 10²⁰ ions/s. Differentiate the potential modes with the centered finite-difference symbol and the published parallel shift at closed ends. Independently differentiate cell means and transform density and velocity. Maximum discrepancy in any of the three per-frame shell statistics below 6×10⁻¹². Check the entire 400 µs and both 200 µs halves against the original rounded radial and winding tables (worst discrepancies below 5.1×10⁻⁷ rate units and 5×10⁻¹⁰ in coherence). Preserve every signed mode in the projected-scale comparisons. Never publish per-frame fields or cuts.

For each matched pair and each time, record the NT − PT difference of the [three signed measures](SEP.md#signed-scale-diagnostics). D is modes 1–2 minus modes 3–5. Lag and smooth use 20 mm separation and 80 mm equal-weight wavelength. Sum over z0–15 or z2–13 separately. For a given window, test the means over x1–11 and x12–34. A hit requires closed < 0 and open > 0. `joint` requires all three hits on the same pair and window. For `adjacent`, replace the regions by x11 and x12. Separately average over pairs before testing, at the same relative start. The pooled sign is not a majority vote.

[sep_time_report.py](sep_time_report.py) uses all 201−N starts for each width N in 4, 8, 16, 32, 50, 100, 200 slots. Every pair thus has equal weight at a given width. Adjacent windows within a sequence start N slots apart; count max(0, 201−2N) double and max(0, 201−3N) triple placements. Zero placements means unavailable, not a measured zero transition probability. For the other-half comparison, consider only windows fully within one 100-slot half, taking the entire opposite half as the reference. Each direction has 101−N starts for N ≤ 100. No frame appears on both sides of any comparison, but placements reuse data.

For each eight-slot interval, sum coherent power and total power separately in the middle 12 poloidal cells before division. Form the [closed-line preference](SEP.md#connection-phases-and-transport) for each k, then average the scores of k3 and k5. A joint reversal within a pair requires positive scores for each requested field and sign in the first window and negative for every one in the next, not just a sign change of their pooled mean.

## Tables

- `windows.csv`: one row per pair, duration, angular support and test. `full` is the pair's 400 µs hit indicator for that support and test. `hit`, `closed`, `open`, `adjacent` count starts. H = hit and M = miss, so HM is loss, MH is gain, HMH is loss then return, MH_whole additionally requires a hit over the combined interval. Lowercase `yy,yn,ny,nn` use the short test first, other-half reference second.
- `summary.csv`: sum event counts, compute pair incidence quantiles and count pairs with a strict majority, all, no or at least one specified sequence. `long_yes/no` condition on the **same test** at 400 µs and thus share observations; `weak29/strong87` use the retrospective |δ| split. `phase1` is the original archive pair, not a modified trajectory. `aligned.csv`: incidence of the panel-average signs by offset.
- `coherence.csv`, `reversals.csv`: pair and panel counts of 16 µs signs and consecutive sign changes. `positive_first` counts eligible positive first windows with a complete second window.
- `restart.csv`: archive estimates at the three fixed E10-SEP-B windows, their rank among same-length windows in this pair, and the unchanged range, mean and shifted result from [shaping.csv](../results/E10/sep/phase/shaping.csv). `audit.csv`: support and numerical checks.

## Reproduction

From the repository root, public tables and figure only:

```sh
set -eu
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
py=e1/.venv/bin/python
src=results/E10/sep/time
tmp=$(mktemp -d)
$py -B -m e10.sep_time_report "$src" "$tmp/tables"
for k in summary reversals; do cmp "$src/$k.csv" "$tmp/tables/$k.csv"; done
$py -B -m pytest -q -c e1/pyproject.toml e10/test_sep_time.py
(cd e1 && uv run --offline --locked --no-sync --with matplotlib==3.11.2 \
  python -B ../results/E10/sep/time/plot.py --out "$tmp")
```

Authorized input holders only: use the existing authenticated panel and local compact cache from [replication](REPLICATION.md#authorized-full-data-reproduction). No retrieval in these commands. Supply a fresh private destination.

```sh
umask 077
$py -Bu -m e10.sep_time "$PANEL" "$COMPACT" "$PRIVATE/pairs"
$py -Bu -m e10.sep_time_report --from-cuts "$PRIVATE/pairs" "$PRIVATE/tables"
```
