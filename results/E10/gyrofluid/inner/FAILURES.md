# Secondary diagnosis: when is there a conservative repair?

Planned after the first PT V stop appeared in the progress log,
before inspecting any new rejected arrays or their rejection codes.
Does not change the solver, survival tests, or any result. No new
evolution or restart.

For every rejected proposal with a raw prefilter state, examine
**all x0 lines**, including those after the reported stop. Separate
nonpositive incoming nodal density, inability to keep both charge and
the two line masses, inadmissible thermal totals, and an implementation
refusal despite feasible constraints. Check feasibility with the actual
choice of points and with all vertices. If line totals fail, test the
same constraints allowing redistribution across the whole x0 cell.
Use a strictly feasible witness, not a temperature inferred from a bad
node. Also report raw cell/vertex density, parallel and perpendicular
failures independently of feasibility. An outer refusal does not imply
that x0 was infeasible. A candidate is not an accepted state.

Where the constraints are feasible, compare the independent analytic
projection and an interior witness with 50% of the maximum admissible
slope fraction instead of the production backoff. Separate violation
of the mathematical constraints from projection roundoff. Measure
actual nodal charge and weighted conservation, positive Gauss and
vertex margins and how much the witness would move. The witness is
static and may erase the very wave under test. Never count it as a
newly surviving run or assume earlier accepted fields would match.
