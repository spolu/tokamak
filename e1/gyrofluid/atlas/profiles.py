"""E10 midplane profiles in E5 shaping viewer units. No inference or simulation."""

import csv
import hashlib
import io
from itertools import batched
from pathlib import Path

import numpy as np
from e0 import floor, moment9

from forecast import e5_panel, exports
from freerun import radial
from gyrofluid import inputs

METRICS = [
    {"key": "ne", "label": "Electron density", "unit": "10¹⁸ m⁻³"},
    {"key": "Te", "label": "Electron temperature", "unit": "eV"},
    {"key": "Ti", "label": "Ion temperature", "unit": "eV"},
    {"key": "exb_turb", "label": "Turbulent particle flux", "unit": "10²⁰ m⁻² s⁻¹"},
    {"key": "Qe", "label": "Electron heat flux", "unit": "kW m⁻²"},
    {"key": "Qi", "label": "Ion heat flux", "unit": "kW m⁻²"},
]
RADII = range(1, 35)
X = [round((i + 0.5) / 3 - 4, 6) for i in RADII]
PROFILES = "2aea5ce24c9ed8318330be41adce594784c0c3d23f7e1fc27f6861cbf882d529"


def reduce(fields, geometry):
    """One snapshot or 100 native SI moment9 frames. Count bad species × time × y per radius."""
    if fields.ndim != 5 or len(fields) not in (1, 100):
        raise ValueError("Expected one frame or a 100-frame window")
    plane = radial.midplane(fields, geometry, RADII)
    f, v, g, w = plane.fields, plane.exb, plane.grad_b, plane.weight
    if not all(np.isfinite(a).all() for a in (f, v, g, w)):
        raise ValueError("Nonfinite midplane stencil")
    bad = (f[:, :2] <= 0).sum(axis=(0, 1, 3))
    good = bad == 0
    v, w = v[:, good], w[good]
    d = moment9.diagnostics(f[:, :, good], v, g[good])
    # Center across the full time × y window, not around each frame's mean.
    turbulent = floor.centered(d["ne"], w) * floor.centered(v, w)
    values = np.stack(
        [
            floor.average(d["ne"], w) / 1e18,
            floor.average(d["Te"], w),
            floor.average(d["Ti"], w),
            floor.average(turbulent, w) / 1e20,
            floor.conductive(d["Te"], d["Gammae"], w) / 1e3,
            floor.conductive(d["Ti"], d["Gammai"], w) / 1e3,
        ]
    )
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite profile")
    profile = np.full((len(METRICS), len(X)), None, dtype=object)
    profile[:, good] = values
    return {"profile": profile.tolist(), "bad": bad.tolist()}


def _record(case, rows):
    first, last = float(rows[0]["first_us"]), float(rows[0]["last_us"])
    if not (first > 0 and abs(last - first - 198) < 0.11):
        raise ValueError("Wrong terminal window")
    profile = [[] for _ in METRICS]
    for i, x, row in zip(RADII, X, rows, strict=True):
        controls = tuple(float(row[k]) for k in ("kappa", "delta", "power_MW"))
        if row["run"] != case.sid or controls != (case.kappa, case.delta, case.power):
            raise ValueError("Wrong training case")
        times = float(row["first_us"]), float(row["last_us"])
        if (int(row["cell"]), float(row["x_cm"])) != (i, x) or times != (first, last):
            raise ValueError("Misaligned radius or clock")
        bad = int(row["ne_bad"]), int(row["ni_bad"])
        if not all(0 <= n <= 100 * 24 for n in bad):
            raise ValueError("Invalid density count")
        for metric, series in zip(METRICS, profile, strict=True):
            raw = row[metric["key"]]
            value = float(raw) if raw else None
            if (value is None) != any(bad) or (value is not None and not np.isfinite(value)):
                raise ValueError("Invalid archive support")
            series.append(value)
    return {
        "id": case.sid,
        "kappa": case.kappa,
        "delta": case.delta,
        "power": case.power,
        "first_us": round(first, 2),
        "last_us": round(last, 2),
        "profile": profile,
    }


def archive(private_root):
    """Read only the frozen train220 shaping table, terminal window B in split order."""
    path = Path(private_root) / "shaping/shaping.csv"
    inputs.guard(
        path,
        path.resolve(),
        Path(__file__).resolve().parent,
        exports.SPLIT.parent / "results/E10/gyrofluid/atlas",
    )
    if path.is_symlink():
        raise ValueError("Linked shaping table")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROFILES:
        raise ValueError("Wrong shaping table")
    rows = (r for r in csv.DictReader(io.StringIO(raw.decode())) if r["window"] == "B")
    cases = zip(e5_panel.training(), batched(rows, len(X)), strict=True)
    return [_record(case, block) for case, block in cases]
