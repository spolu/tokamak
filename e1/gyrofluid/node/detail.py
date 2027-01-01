"""Post hoc checks: which radial band lost phase, and do the two steps give the same wave?"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.geometric import chart, reference
from gyrofluid.inner import audit, dynamics, static
from gyrofluid.kinetic.measure import SCALES
from gyrofluid.ladder.cases import MODES, verify
from gyrofluid.node import reduce, run, waves
from gyrofluid.positive.oracle import positive
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import ratio, require

BANDS = {
    "x0": slice(0, 1),
    "x1": slice(1, 2),
    "x2-35": slice(2, 36),
    "x1-35": slice(1, 36),
    "all": slice(36),
}


def bands(a, b):
    require(a.shape == b.shape == (36, 16), "mode axes")
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    terms = []
    total = waves.alignment(a, b)[0]
    for key, sl in BANDS.items():
        u, v = a[sl], b[sl]
        # Evaluate resolution on the original domain, even for one ring.
        sa, sb = (np.pad(q, ((0, 36 - len(q)), (0, 0))) for q in (u, v))
        cosine, coherence, deg = waves.alignment(sa, sb)
        q = np.vdot(u, v) / (norm_a * norm_b) if total is not None else None
        terms.append(
            {
                "band": key,
                "power": ratio(np.vdot(u, u).real, norm_a**2),
                "ref_power": ratio(np.vdot(v, v).real, norm_b**2),
                "cos": cosine,
                "coherence": coherence,
                "deg": deg,
                "contribution": q.real if q is not None else None,
                "quadrature": q.imag if q is not None else None,
            }
        )
    if total is not None:
        np.testing.assert_allclose(sum(r["contribution"] for r in terms[:3]), total, atol=2.0e-15)
        for k in ("power", "ref_power"):
            np.testing.assert_allclose(sum(r[k] for r in terms[:3]), 1.0, rtol=1.0e-14)
    return terms


def comparison(a, b, ref, k):
    p = [dynamics.spectrum(x)[1] for x in (a, b, ref)]
    i = int(np.argmax(p[-1]))
    z = [waves.fluctuations(x) for x in (a, b)]
    u, v = (waves.summary(x, k)[1] for x in (a, b))
    return {
        "coarse_peak": int(p[0].argmax()) + 1 if p[0].sum() else None,
        "fine_peak": int(p[1].argmax()) + 1 if p[1].sum() else None,
        "kinetic_peak": i + 1 if p[2].sum() else None,
        "peak_resolved": int(np.sqrt(p[2][i]) > waves.RESOLVED),
        "coarse_share": ratio(p[0][i], p[0].sum()) if p[2].sum() else None,
        "fine_share": ratio(p[1][i], p[1].sum()) if p[2].sum() else None,
        "kinetic_share": ratio(p[2][i], p[2].sum()),
        "whole": waves.alignment(*z)[0],
        "target": waves.alignment(u, v)[0],
        "rms_ratio": waves.gain(np.sqrt(p[0].sum()), np.sqrt(p[1].sum())),
    }


def constraint(pair, j):
    """Necessary conditions under fixed endpoint charge and fixed species sums."""
    require(pair.shape == (2, 8, 4) and j.shape == (8,), "constraint layout")
    w = j @ reference.HATS
    require((w > 0).all(), "negative vertex weights")
    totals = pair.transpose(0, 2, 1) @ w
    den = pair[..., 0].min(axis=0)
    result = {"cell_common": np.average(den, weights=w), "cell_ok": int(positive(totals).all())}
    for i in range(0, 8, 2):
        sl = slice(i, i + 2)
        part = pair[:, sl].transpose(0, 2, 1) @ w[sl]
        line = result | {"pair": i, "line_common": np.average(den[sl], weights=w[sl])}
        for s, (n, m, h, p) in zip(("e", "i"), part, strict=True):
            line[s + "_line_ok"] = int(positive(np.asarray((n, m, h, p))))
            line[s + "_Tpar_eV"] = 100 * (2 * (h - p) / n - (m / n) ** 2) if n > 0 else None
        yield line


def measure(root, job, source, dest):
    inputs.guard(root, job, source, dest, Path(__file__).parent)
    plan, _, folder = response.checked(job, {reduce.REV})
    code = "".join(
        v for k, v in sorted(plan["files"].items()) if not k.startswith(("input/", "geometry/"))
    )
    require(hashlib.sha256(code.encode()).hexdigest() == reduce.PIN, "wrong solver")
    with (source / "waves.csv").open() as f:
        records = list(csv.DictReader(f))
    rows = {(r["run"], r["arm"], r["scheme"], int(r["sub"]), int(r["frame"])): r for r in records}
    require(len(rows) == len(records), "duplicate score")
    splits = []
    pairs = []
    refusals = []
    used = set()
    for sid, arm, first in run.STARTS:
        g, snaps = cases.load(root, sid, 24)
        _, (_, times, _), state, _ = verify(root, sid)
        k = MODES[sid]
        for s in run.ARMS:
            samples = {}
            for sub in waves.STEPS:
                req = (sid, arm, first, s, sub)
                path = folder / run.name(req)
                inputs.guard(path, dest)
                record = json.loads((path / "receipt.json").read_bytes())
                require(tuple(record["request"]) == req, "wrong lane")
                density = (
                    np.fromfile(path / "density.f64", "<f8").reshape(-1, 36, 16, 24).swapaxes(2, 3)
                )
                for i, a in enumerate(density):
                    frame = first + i
                    key = (sid, arm, s, sub, frame)
                    r = rows[key]
                    used.add(key)
                    if i <= 1:
                        clock, dg = snaps[frame]
                        b = dg[0, ..., 0]
                    else:
                        clock = times[frame]
                        b = state(frame)[0] / SCALES[0]
                    require(float(r["time_us"]) == clock * 1.0e6, "snapshot clock")
                    meta = {
                        "run": sid,
                        "arm": arm,
                        "scheme": s,
                        "frame": frame,
                        "time_us": clock * 1.0e6,
                        "k": k,
                    }
                    full = int(r["full"])
                    if first:
                        terms = bands(waves.summary(a, k)[1], waves.summary(b, k)[1])
                        if terms[-1]["cos"] is not None:
                            np.testing.assert_allclose(
                                terms[-1]["cos"], float(r["cos"]), atol=1.0e-13
                            )
                        splits.extend(meta | {"sub": sub, "full": full} | d for d in terms)
                    if sub == 1000:
                        samples[i] = a, full
                    elif i in samples:
                        coarse, admitted = samples[i]
                        pairs.append(
                            meta
                            | {"both_full": int(full and admitted)}
                            | comparison(coarse, a, b, k)
                        )
                log = (path / "run.log").read_text().splitlines()
                for stop in (v.split() for v in log if v.startswith("INNER_FAIL ")):
                    _, cause, _, cell, node = stop
                    z, y = divmod(int(cell), 24)
                    raw = np.fromfile(path / "failure.f64", "<f8").reshape(audit.SHAPE)
                    values = static.E @ raw[:, 0, z, y]
                    j = chart.nodal(g)[0, z, :, 0]
                    for d in constraint(values, j):
                        refusals.append(
                            dynamics.label(req)
                            | {
                                "cause": cause,
                                "z": z,
                                "y": y,
                                "reported": int(d["pair"] == int(node)),
                            }
                            | d
                        )
    require(used == set(rows), "unpaired records")
    response.output(dest, {"bands": splits, "steps": pairs, "lines": refusals})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
