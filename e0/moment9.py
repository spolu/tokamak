"""Native E0 forecast channels. No inverse-density factors in the forecast state."""

import numpy as np

from e0.physics import CORE, EV, MASS, UNITS

SPECIES = ("elc", "ion")
MOMENTS = {"M0": "m^-3", "M1": "m^-2 s^-1", "M2par": "m^-1 s^-2", "M2perp": "m^-1 s^-2"}
FIELDS = tuple(f"{s}_{k}" for k in MOMENTS for s in SPECIES) + ("phi",)


class Moment9:
    """Time-slice view of checksum-verified core/extended arrays. No fourth export."""

    def __init__(self, core, extended, a, b):
        labels = b["fields_component_units"]
        if (
            core.ndim != 5
            or core.shape[1] != 9
            or core.dtype != np.dtype("<f4")
            or extended.dtype != core.dtype
            or not all(core.shape[0] == len(a[k]) for k in ("frame", "time_s", "revision"))
            or extended.shape != (len(core), len(labels), *core.shape[2:])
            or tuple(a["fields"]) != CORE
            or tuple(a["units"]) != UNITS
            or any(a[k] != b[k] for k in ("frame", "time_s", "revision"))
        ):
            raise ValueError("Incompatible moment grids, fields or clocks")

        def index(name, unit):
            hits = [i for i, (field, _, _) in enumerate(labels) if field == name]
            if len(hits) != 1 or tuple(labels[hits[0]]) != (name, 0, unit):
                raise ValueError("Missing or ambiguous moment: " + name)
            return hits[0]

        self.indices = [index(f"{s}_{k}", u) for k, u in MOMENTS.items() for s in SPECIES]
        self.total = [index(s + "_M2", MOMENTS["M2par"]) for s in SPECIES]
        if any(name in FIELDS or name in ("elc_M2", "ion_M2") for name, _ in b["missing"]):
            raise ValueError("Missing native moments")
        self.core = core
        self.extended = extended
        self.ndim = core.ndim
        self.shape = core.shape

    def __len__(self):
        return len(self.core)

    def __getitem__(self, sl):
        if not isinstance(sl, slice):
            raise TypeError("Select a time slice")
        a = np.empty((len(range(*sl.indices(len(self)))), *self.shape[1:]), dtype=self.core.dtype)
        a[:, :8] = self.extended[sl][:, self.indices]
        a[:, 8] = self.core[sl, 8]
        return a

    def checks(self, batch=8):
        """Pooled RMS identities on the actual exported cell means, in float64."""
        err, ref = np.zeros((2, 4))
        for i in range(0, len(self), batch):
            sl = slice(i, i + batch)
            x = self[sl].astype("f8")
            truth = np.concatenate(
                (self.core[sl, :2], self.extended[sl][:, self.total]), axis=1
            ).astype("f8")
            pred = np.concatenate((x[:, :2], x[:, 4:6] + x[:, 6:8]), axis=1)
            err += ((pred - truth) ** 2).sum(axis=(0, 2, 3, 4))
            ref += (truth**2).sum(axis=(0, 2, 3, 4))
        if not np.all(np.isfinite(err) & np.isfinite(ref) & (ref > 0)):
            raise ValueError("Invalid M0/M2 support")
        return np.sqrt(err / ref)

    def cut(self, sl, ix, iz):
        def plane(x):
            return np.take(x[sl, ..., iz], ix, axis=-2)

        return np.stack(
            [plane(self.extended[:, i]) for i in self.indices] + [plane(self.core[:, 8])], axis=1
        )


def nonpositive(x):
    """Count undefined temperature separately as nonpositive density. Never divide here."""
    n, m1, par, perp = np.split(np.asarray(x[:, :8], dtype="f8"), 4, axis=1)
    return np.concatenate([n <= 0, (n > 0) & (n * par <= m1**2), (n > 0) & (perp <= 0)], axis=1)


def diagnostics(x, exb_x, grad_b_x):
    """Recover midplane physics from moment means and geometry/potential drift terms."""
    x = np.asarray(x, dtype="f8")
    if (
        x.ndim != 4
        or x.shape[1] != 9
        or exb_x.shape[1:] != grad_b_x.shape
        or x[:, 0].shape != exb_x.shape
        or not np.isfinite(x).all()
        or np.any(x[:, :2] <= 0)
    ):
        raise ValueError("Invalid moment cut or nonpositive midplane density")
    out = {"phi": x[:, 8]}
    for c, (s, tag, sign) in enumerate((("elc", "e", -1), ("ion", "i", 1))):
        n = x[:, c]
        u = x[:, 2 + c] / n
        par = (MASS[s] / EV) * (x[:, 4 + c] / n - u**2)
        perp = (MASS[s] / (2 * EV)) * x[:, 6 + c] / n
        temp = (par + 2 * perp) / 3
        gamma = n * (exb_x + sign * perp * grad_b_x)
        out.update(
            {
                "n" + tag: n,
                "u" + tag: u,
                "Tpar" + tag: par,
                "Tperp" + tag: perp,
                "T" + tag: temp,
                "Gamma" + tag: gamma,
                "thermal" + tag: 1.5 * EV * temp * gamma,
            }
        )
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Nonfinite moment diagnostics")
    return out
