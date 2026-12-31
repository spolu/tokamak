# E10 hierarchy · spatial charge test at twice the resolution

Post hoc extension; no new trajectory and no holdout claim. The first
[diagnostic](load.csv) already showed a large reduction of the error in
the k=11 NT and k=7 PT binormal potential derivative when the same
bilinear perpendicular solve uses measured **spatial** coefficients of
charge in addition to the cell mean. In contrast, the autonomous
hierarchy lost both modes at every velocity order. Neither observation
shows what a solver evolving spatial moments would do.

We have seen the [refined spectra](../autonomous/STARTUP.md) and the
[potential slope vs its mean](derivative.csv) on both grids. Before
evaluating the *charge to field map* at 48 binormal cells:

* Use the original native y48 snapshots at onset: NT frame 5, PT frame 6,
  fixed k=22 in both. Use the same axisymmetric x,z geometry and sector,
  changing only Δy and the corresponding twist in grid cells. No fit.
* Predict that supplying the four in-plane charge coefficients (1, x, y,
  xy) reduces relative L2 error of the k=22 binormal potential derivative
  to **below 0.30 and less than half the mean-only error in both shapes**.
  Compare against the same bilinear solve with only the constant load.
  Also predict that mean + measured y improves over mean alone on both.
  Compare the whole complex x,z array including the lower twist boundary.
* Report the same comparisons at frame 8 at each shape’s leading density
  mode (3 NT, 7 PT) regardless of outcome, with no numerical threshold.
  Keep all original-grid results. Include the centred finite-volume
  baseline, three analytical slope rules and an oracle complex scalar.
  An oracle can see the target; it is not a forecast.

These are simultaneous field diagnostics with genuine native density
coefficients. The measured spatial slopes are **not** available to the
autonomous hierarchy. No measured potential enters either field solve.
