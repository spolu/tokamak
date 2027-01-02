"""Post hoc symmetry check on the three signed k4 settings, using only saved cell means."""

import csv
import hashlib
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.buffer.probes import SETTINGS
from gyrofluid.flux.score import rms
from gyrofluid.geometric import chart
from gyrofluid.mixing import run, shear
from gyrofluid.mixing.reduce import PIN, REV
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import ratio, require
from gyrofluid.twist.compare import keys


def signals(plus, minus, cold):
    require(plus.shape == minus.shape == cold.shape == (36, 16, 24), "incomplete k4 fields")
    odd = (plus - minus) / 2
    even = ((plus - cold) + (minus - cold)) / 2
    mean = even.mean(-1)
    power = (even**2).mean(-1)
    second = 2 * abs(np.fft.rfft(even, axis=-1, norm="forward")[..., 8]) ** 2
    return even, {
        "even_rms": rms(even),
        "odd_rms": rms(odd),
        "even_odd": ratio(rms(even), rms(odd)),
        "mean_share": ratio(np.sum(mean**2), power.sum()),
        "k8_share": ratio(second.sum(), power.sum()),
        "pair_share": ratio(power[:2].sum(), power.sum()),
        "peak_x": int(power.sum(1).argmax()) if power.sum() else None,
    }


def scaling(full, half):
    r = ratio(rms(full), rms(half))
    return {
        "full_over_half": r,
        "exponent": np.log2(r) if r else None,
        "cos": ratio(np.vdot(full, half).real, np.linalg.norm(full) * np.linalg.norm(half)),
        "linear_error": ratio(rms(full - 2 * half), rms(full)),
    }


def measure(root, job, source, dest):
    inputs.guard(root, job, source, dest, Path(__file__).parent)
    plan, proof, out = response.checked(job, {REV})
    files = plan["files"]
    pin = hashlib.sha256(
        "".join(
            files[k] for k in sorted(files) if not k.startswith(("geometry/", "input/"))
        ).encode()
    ).hexdigest()
    require(not proof["exit"] and pin == PIN, "need complete mixing outputs")
    with (source / "probes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 24 and all(r["eligible"] == "1" for r in rows), "need clean signed pairs")
    scores = {
        (r["scheme"], int(r["sub"]), int(r["factor"]), int(r["frame"])): float(r["even_odd"])
        for r in rows
    }
    values = {}
    results = []
    ratios = []
    for arm in run.ARMS:
        for f, sub in SETTINGS:
            trio = []
            for req in keys("00194", arm, 4, f, sub):
                d = out / run.name(req)
                inputs.guard(d)
                data = np.fromfile(d / "density.f64", "<f8").reshape(3, 36, 16, 24)
                require(np.isfinite(data).all(), "invalid density")
                trio.append(data)
            for frame in (1, 2):
                tag = arm, sub, f, frame
                v, metrics = signals(*(t[frame] for t in trio))
                np.testing.assert_allclose(
                    metrics["even_odd"], scores[tag], rtol=1.0e-12, atol=1.0e-15
                )
                values[tag] = v
                results.append({"scheme": arm, "sub": sub, "factor": f, "frame": frame} | metrics)
        for frame in (1, 2):
            ratios.append(
                {"scheme": arm, "frame": frame}
                | scaling(values[arm, 1000, 1, frame], values[arm, 1000, 2, frame])
            )
    with (source / "scores.csv").open() as stream:
        scores = list(csv.DictReader(stream))
    require(
        len(scores) == 8 and all(r["eligible"] == "1" for r in scores),
        "need complete measured panel",
    )
    g, _ = cases.load(root, "00194", 24)
    tables = {"even": results, "scaling": ratios, "shear": []}
    books = {}
    for req in run.PANEL:
        if req[:3] != run.RADIAL:
            continue
        d = out / run.name(req)
        inputs.guard(d)
        poly = np.fromfile(d / "polynomial.f64", "<c16").reshape(11, 2, 16, 8, 60)
        mat = np.fromfile(d / "coupling.f64", "<c16").reshape(11, 16, 2, 8, 2, 8)
        books[req[3:]] = (poly, mat)
    shear.measure(chart.nodal(g), books, tables)
    response.output(dest, tables)


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
