# Which directions must exchange energy? · Exploratory

After the parity analysis, an exploratory scan of the ten affected
cells found that x-only vertex line totals were inadmissible but x–z
block totals were admissible. Extend the check to **every** core DG
cell in all eight raw refusals (x0–10, not the hybrid region). No
additional integrations. This is intentionally a post hoc question.

For each candidate partition of the eight vertices into x, y or z
pairs, xy, xz or yz faces, or a full cell, require exact pointwise
charge and within-block conservation of species density, momentum,
total energy and perpendicular pressure, with the original dual
Jacobian weights. A letter means that exchange is allowed along that
direction. For example xz leaves the two y endpoints independent, so
retains all binormal marginals. Compare cells meeting these strict
feasibility conditions with cells allowing energy redistribution alone.
Report conditions separately at the ten immediate sites and elsewhere.

For strictly positive vertex density n and perpendicular pressure P,
energy alone suffices within a block iff $\sum w Q>0$ per species,
where $Q=H-P-m^2/(2n)$. Otherwise, for a joint correction require the
weighted species totals strictly inside the admissible cone and the
weighted mean of the lesser density positive. Necessity follows from
convexity of the cone and charge conservation. Sufficiency follows
from a constant lesser density and uniform species velocity and
specific energies within each affected block. Check constructed
witnesses after returning to Gauss space. The centers show feasibility,
not minimum movement or a recommended numerical map. No pooling
between cells. No relaxation of the primary trial or new success gate.
