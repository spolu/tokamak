"""Static, post hoc conditioning of the refused vertex map. No time evolution."""

from decimal import Decimal as D
from decimal import localcontext
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.geometric.chart import nodal
from gyrofluid.inner import audit, dynamics, oracle, run, static
from gyrofluid.ladder.cases import verify
from gyrofluid.positive.oracle import positive
from gyrofluid.spatial.score import require

FRACTION = 2.0**-40


def _decimal(a):
    return np.vectorize(D.from_float, otypes=[object])(np.asarray(a, float))


def _matrix(r):
    near = (1 + r) / 2
    edge = np.array([[near, 1 - near], [1 - near, near]], object)
    return np.kron(edge, np.kron(edge, edge))


def _q(u):
    n, m, h, p = u
    return h - p - m * m / (2 * n)


def _ok(u):
    return u[0] > 0 and u[3] > 0 and _q(u) > 0


def _backoff(b):
    b = min(b, 1 - D(2) ** -42)
    return b * (1 - (1 - b) / 100)


def _line(pair, w):
    """Re-evaluate the exact algorithm including the fixed 42 bisections."""
    mass = pair[..., 0]
    small = mass.min(axis=0)
    if small.min() <= 0:
        mean = (w @ small) / w.sum()
        require(mean > 0, "nonpositive common mass")
        mass += (1 - _backoff(mean / (mean - small.min()))) * (mean - small)
    kinds = []
    for row in pair:
        if all(map(_ok, row)):
            kinds.append("identity")
            continue
        total = w @ row
        require(_ok(total), "bad totals")
        h = sum(weight * _q(u) for weight, u in zip(w, row, strict=True))
        base = row.copy()
        if h > 0 and row[:, 3].min() > 0:
            kinds.append("energy")
            for i, (n, m, _, p) in enumerate(row):
                base[i, 2] = p + m * m / (2 * n) + n * h / total[0]
        else:
            kinds.append("joint")
            base[:, 1:] = row[:, :1] * (total[1:] / total[0])
        require(all(map(_ok, base)), "anchor")
        lo, hi = D(0), D(1)
        for _ in range(42):
            mid = (lo + hi) / 2
            if all(map(_ok, row + (base - row) * (1 - mid))):
                lo = mid
            else:
                hi = mid
        row += (base - row) * (1 - _backoff(lo))
        require(all(map(_ok, row)), "incorrect nominal backoff")
    return kinds


def precision(raw, j, s, b, digits):
    """Isolate the sensitivity to rounding Gauss storage alone."""
    with localcontext() as ctx:
        ctx.prec = digits
        e = _matrix(D(3).sqrt())
        h = _matrix(1 / D(3).sqrt())
        u = _decimal(raw)
        w = h.T @ _decimal(j)
        v = e @ u
        a = v.copy()
        for i in range(0, 8, 2):
            kinds = _line(a[:, i : i + 2], w[i : i + 2])
            if i == b - b % 2:
                kind = kinds[s]
        y = u + h @ (a - v)
        require(all(map(_ok, y.reshape(-1, 4))), "incorrect Gauss state")
        n, m, energy, p = a[s, b]
        q = _q(a[s, b])
        # At fixed m,H,P, equality occurs at n' = m²/(2(H−P)).
        critical = n * q / (energy - p)
        scale = D(2) ** -53 * (abs(e[b]) @ abs(y[s, :, 0]))
        rounded = e @ _decimal(y)
        return {
            "component": kind,
            "raw_n": float(v[s, b, 0]),
            "repaired_n": float(n),
            "speed": float(abs(m / n)),
            "Q": float(q),
            "critical_dn": float(critical),
            "unit_scale": float(scale),
            "reserve_units": float(critical / scale),
            "rounded_dn": float(rounded[s, b, 0] - n),
            "rounded_Q": float(_q(rounded[s, b])),
            "rounded_positive": int(_ok(rounded[s, b])),
        }


def center(a, w):
    """A strictly positive pair with the same charge and weighted species totals."""
    total = w @ a
    common = a[..., 0].min(axis=0)
    n = a[..., 0] + (w @ common / w.sum() - common)
    require(n.min() > 0 and positive(total).all(), "infeasible pair")
    return n[..., None] * (total[:, None, :] / total[:, None, :1])


def buffer(raw, j, *, collect=None):
    """Compare binary64 analytic projection and a tiny additional move toward the center."""
    e = oracle._E
    h = oracle._G
    w = h.T @ j
    a = e @ raw
    nominal = a.copy()
    alt = a.copy()
    changed = False
    for i in range(0, 8, 2):
        sl = slice(i, i + 2)
        if positive(a[:, sl]).all():
            continue
        changed = True
        oracle._pair(nominal[:, sl], w[sl])
        alt[:, sl] = nominal[:, sl] + FRACTION * (center(a[:, sl], w[sl]) - nominal[:, sl])
    baseline = raw + h @ (nominal - a)
    proposal = raw + h @ (alt - a)
    if collect is not None:
        collect.append(proposal)

    def holds(v):
        return positive(v).all() and positive(e @ v).all() and positive(static.E @ v).all()

    scale = np.max(abs(raw))
    charge = abs((proposal[1, :, 0] - proposal[0, :, 0]) - (raw[1, :, 0] - raw[0, :, 0])).max()
    diff = ((e @ proposal - a) * w[None, :, None]).reshape(2, 4, 2, 4).sum(axis=2)
    mag = (abs(a) * w[None, :, None]).reshape(2, 4, 2, 4).sum(axis=(2, 3))
    error = (abs(diff).sum(axis=2) / mag).max()
    require(error < 1e-12 and charge < 1e-12, "nonconservative static witness")
    return {
        "changed": int(changed),
        "nominal_bad": int(not holds(baseline)),
        "buffered_bad": int(not holds(proposal)),
        "extra": abs(proposal - baseline).max() / scale,
        "line_error": error,
        "charge_error": charge,
        "min_Q": min(oracle._q(e @ proposal).min(), oracle._q(static.E @ proposal).min()),
    }


def measure(root, job, dest, exe):
    inputs.guard(root, job, dest, exe, Path(__file__).parent)
    _, proof, folder = response.checked(job, {audit.REV})
    require(proof["exit"] == 1, "different panel")
    rows = []
    for sid in ("00194", "00222"):
        jac = nodal(verify(root, sid)[0])[0, :, :, 0]
        for req in run.PANEL:
            if req[0] != sid or req[3] != "V":
                continue
            here = folder / run.name(req)
            inputs.guard(here)
            log = (here / "run.log").read_text().splitlines()
            (site,) = [r for r in log if r.startswith("INNER_FAIL ")]
            require(
                site.startswith("INNER_FAIL roundtrip 1 ") and log.count("PROPOSING 1") == 1,
                "different refusal",
            )
            s, loc, b = map(int, site.split()[2:])
            z, y = divmod(loc, 24)
            a = np.fromfile(here / "failure.f64", "<f8").reshape(audit.SHAPE)[:, 0]
            at = a[:, z, y]
            info = precision(at, jac[z], s, b, 60)
            require(info == precision(at, jac[z], s, b, 90), "unstable decimal reference")
            fixed = []
            probes = [buffer(a[:, m, n], jac[m], collect=fixed) for m, n in np.ndindex(16, 24)]
            # The frozen C++ map must see every interior witness as already valid.
            verified = 0
            for expected, (ledger, out) in zip(
                fixed, static.evaluate(exe, fixed, np.repeat(jac, 24, axis=0), True), strict=True
            ):
                require(ledger[0] == 0 and np.array_equal(expected, out), "C++ changed witness")
                verified += 1
            info["native_identity"] = verified
            result = {
                k: sum(v[k] for v in probes) for k in ("changed", "nominal_bad", "buffered_bad")
            }
            result.update(
                {k: max(v[k] for v in probes) for k in ("line_error", "charge_error", "extra")}
            )
            rows.append(
                dynamics.label(req)
                | {"z": z, "y": y, "vertex": b}
                | info
                | result
                | {"cells": len(probes), "min_Q": min(v["min_Q"] for v in probes)}
            )
    require(len(rows) == 8, "incomplete panel")
    response.output(dest, {"reserve": rows})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
