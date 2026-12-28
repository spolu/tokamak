# E10-C8-I · Difference score and reproduction

[Report](README.md) · [Frozen tests](PLAN.md) · [Later extension](SPLIT.md)

Use [T’s verified observations](../theory/METHOD.md), [D’s signed displacements](../diamagnetic/METHOD.md) and original ion coefficient. No new inference. Within a simulation, compare each of 19 sampled origins in the last 200 frames with each later one (171 comparisons). The origins are separated by multiples of 20 µs. **Each measured rotation spans 2 µs**, not the distance between origins. At fixed x,z and signed mode k write C(t) = Z(t+1,k) conj Z(t,k). For origins a,b define

    Q = C(b) conj(C(a))
    M = sqrt(|Q|)
    change loss = M [1 − cos(arg Q + 2π k (d(b)−d(a))/12)].

The 12 in the denominator is the displacement unit, also for the 24-point native-density transform. Sum modes 1–5, both signs, remaining positions and time pairs inside each run. Negative modes are conjugated before applying the positive-k formula, never pooled across signs before differencing. A zero-amplitude product has zero loss for every candidate (104,779 exact zeros across all three signals, including negative modes of analytic signals). No angle threshold, unwrapping, clipping or outlier rejection. Single-origin levels use |C| in place of M. Every time-independent offset cancels in the difference, including a different offset at each k. This statement concerns additive **phase** corrections, not amplitude-dependent changes to the underlying signal.

## Tables

- [paired.csv](paired.csv) lists 1 − loss(rule)/loss(reference) by signal and region. Median and extrema over 16 simulations; wins count positive values. [cases.csv](cases.csv) contains **loss ratios to E**, not gains. [history.csv](history.csv) and [history-cases.csv](history-cases.csv) follow the same respective conventions, at matched later origins. No weighting by the number of matched cases in each run. No independence assumption across times, wavelengths, sites, powers or triangularity signs.
- [support.csv](support.csv): counts before summing signed modes. For a contrast, weight fraction uses the sum of M on the same region and signal across all pairs as denominator. The mean profile is over y, not a time average. Closed = patches 0–5, SOL = 6–17. The last closed radial derivative uses a neighbor on the open side. [modes.csv](modes.csv) and [powers.csv](powers.csv) give closed-density reductions.
- Sample names: levels = individual observations. All = all pairs. E_match = |ΔE| ≤ 0.05. Pressure = E_match with |Δ(Sₑ/2)| ≥ 0.10. Disagree = E_match with |Δ(Sₑ/2 − β Sᵢ)| ≥ 0.10. Top20 = ceil(20% of site-pairs) with largest absolute disagreement **per simulation and region**, stable sorting, no E restriction. Early and late use pairs contained within first 9 and last 10 origins respectively. No times in common. Thresholds in binormal patches per 2 µs. A 0.1-patch difference corresponds to about 768 m/s in y coordinates.
- Legacy is 1.25 E. Half is E + Sₑ/2; reverse subtracts the same pressure term. Ion uses E + β Sᵢ with β=−0.6854928432463464 from D. N is the electron density-gradient contribution; H is the exact remainder relative to Sₑ. Split uses [D's original pilot-only modal loss](../diamagnetic/METHOD.md) for the frozen value pair, on levels, with columns N,H. All nine bounded starts agreed. [Fitted coefficients](summary.json). No tuning on temporal contrasts or new cases.
- Past and hybrid use a growing arithmetic mean of the earlier origins only (not the whole 2 µs sequence). Neither is a cold or autonomous forecast. The extension used the same validation panel after observing the main outcomes.
- [Independent check](verification.json): positive density modes via a direct 24-point trigonometric projection, explicit angles and a separate matching implementation. Matched 384 sample counts exactly and 1,776 density loss sums to 1.40 × 10⁻¹⁴ relative, including the history comparison. Theoretical invariance tests also use independent signs of a complex synthetic wave with arbitrary static phases.

## Reproduce

After [T's observation collection](../theory/METHOD.md) in a fresh D, from the repository root:

```sh
set -eu
umask 077
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
py=e1/.venv/bin/python
"$py" -B -m e10.c8_identify "$ROOT" "$D" --calibrate-only
"$py" -B -m e10.c8_identify "$ROOT" "$D"
"$py" -B -m e10.c8_identify_report "$ROOT" "$D" "$D/identification"
"$py" -B -m e10.c8_identify_check "$ROOT" "$D" "$D/identification"
```

Only the last aggregate folder is public. Tests and figure need no raw data:

```sh
PYTHONPATH=e1:. e1/.venv/bin/python -B -m pytest -q -c e1/pyproject.toml e10/test_c8_identify.py
(cd e1 && uv run --locked --with matplotlib==3.11.2 python -B ../results/E10/c8/identification/plot.py)
```

[Matching](../../../../e10/c8_identify.py) · [Forecast and summary](../../../../e10/c8_identify_report.py) · [Verification](../../../../e10/c8_identify_check.py) · [Figure](plot.py)
