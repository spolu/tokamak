"""Post hoc: separate the common and opposite parts of the two-cell density wave."""

import csv
import hashlib
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.flux import budget, reduce, run, score
from gyrofluid.geometric import chart
from gyrofluid.inner import audit
from gyrofluid.limiter.panel import initial
from gyrofluid.node import waves
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import ratio, require


def split(x):
    require(x.shape[:2] == (2, 16), "two radial rings expected")
    return np.stack((x[0] + x[1], x[0] - x[1])) / np.sqrt(2)


def pair_mode(n, jac):
    require(n.shape == (2, 16, 24, 8), "two-cell Gauss density")
    raw = (n * jac[:, :, None, :]).mean(-1)
    return (
        np.sqrt(2)
        * np.fft.rfft(raw - raw.mean(-1, keepdims=True), norm="forward", axis=-1)[..., 11]
    )


def share(c, d):
    return 0.5 + np.vdot(c, d).real / (np.vdot(c, c).real + np.vdot(d, d).real)


def comparison(tag, model, reference):
    a, b = map(split, (model, reference))
    err = budget.powers(a - b)
    p, q = budget.powers(a), budget.powers(b)
    np.testing.assert_allclose(
        [p.sum(), q.sum(), err.sum()],
        [np.vdot(v, v).real for v in (model, reference, model - reference)],
        rtol=3.0e-13,
        atol=1.0e-26,
    )
    row = dict(tag)
    row.update(
        model_c_kinetic_d=share(a[0], b[1]),
        kinetic_c_model_d=share(b[0], a[1]),
    )
    for key, v in (("model", model), ("kinetic", reference)):
        channels = split(v)
        np.testing.assert_allclose(share(*channels), budget.fraction(v), atol=1.0e-14)
        row[key + "_x0_pair"] = share(*channels)
        row[key + "_cd_cos"] = waves.alignment(*channels)[0]
        c, h, d = waves.alignment(*v)
        row.update({key + "_cos": c, key + "_coherence": h, key + "_deg": d})
    row.update(
        pair_error=score.norm_error(model, reference), common_error_floor=np.sqrt(err[0] / q.sum())
    )
    for i, k in enumerate(("common", "opposite")):
        c, h, d = waves.alignment(a[i], b[i])
        row.update(
            {
                k + "_share": ratio(p[i], p.sum()),
                k + "_ref_share": ratio(q[i], q.sum()),
                k + "_error_share": ratio(err[i], err.sum()),
                k + "_amplitude_ratio": score.rms(a[i]) / score.rms(b[i]),
                k + "_cos": c,
                k + "_coherence": h,
                k + "_deg": d,
            }
        )
    return row


def allocate(u, bins, parts):
    require(parts in (1, 2, 5, 10) and bins.shape == (10, 2, 16, 51), "subdivision")
    accum = np.zeros(51)
    a = u
    for h in np.split(bins, parts):
        a, chunk = budget.partition(a, h.sum(0))
        accum += chunk
    np.testing.assert_allclose(
        accum[:-1].sum(), budget.fraction(a) - budget.fraction(u), atol=1.0e-7
    )
    return accum


def contributions(u, v, k0, k1, bins):
    terms = split(bins.sum(0))
    actual = split(v - u)
    target = split(k1 - k0)
    columns = {}
    initial_pair, final_pair = split(u), split(v)
    for i, key in enumerate(("common", "opposite")):
        direction = final_pair[1 - i].conj() / np.vdot(v, v).real
        bias = (direction @ terms[i]).real
        seed = (direction @ initial_pair[i]).real
        np.testing.assert_allclose(
            [seed + bias[:-1].sum(), seed + bias[-1]], budget.fraction(v) - 0.5, atol=2.0e-8
        )
        columns[key + "_bias"] = bias
        columns[key + "_seed"] = [seed if j == 50 else None for j in range(len(bias))]
        require(score.norm_error(terms[i, :, -1], actual[i]) < 1.0e-6, "pair increment")
        for name, w in (("fluid", actual[i]), ("kinetic", target[i])):
            proj = budget.project(w, terms[i])
            columns[f"{key}_{name}_re"] = proj.real
            columns[f"{key}_{name}_im"] = proj.imag
    for parts in (1, 2, 5, 10):
        columns[f"share_{parts}"] = allocate(u, bins, parts)
    for j in range(len(budget.LABELS)):
        norms = np.linalg.norm(terms[..., j], axis=1)
        yield (
            budget.label(j)
            | {"common_to_opposite": ratio(*norms)}
            | {k: t[j] for k, t in columns.items()}
        )


def measure(root, job, source, dest):
    inputs.guard(root, job, source, dest, Path(__file__).parent)
    plan, _, folder = response.checked(job, {reduce.REV})
    files = plan["files"]
    text = "".join(v for k, v in sorted(files.items()) if not k.startswith(("input/", "geometry/")))
    require(hashlib.sha256(text.encode()).hexdigest() == reduce.PIN, "solver mismatch")
    with (source / "scores.csv").open() as f:
        scores = list(csv.DictReader(f))
    by_key = {(r["scheme"], int(r["sub"])): r for r in scores}
    require(
        len(by_key) == len(scores) == len(run.PANEL)
        and all(r["full"] == r["closed"] == "1" and r["touched"] == "0" for r in scores),
        "needs the full eligible panel",
    )
    g, snaps = cases.load(root, "00194", 24)
    start = initial(snaps[4][1], "radial")
    packed = cases.packet(g, start)
    require(
        hashlib.sha256(packed).hexdigest() == files[str(run.paths(run.STARTS[0])[0])],
        "wrong initial state",
    )
    u = np.frombuffer(packed, "<f8", offset=36 * 16 * 20 * 8).reshape(2, 36, 16, 24, 8, 6)[
        0, :2, ..., 0
    ]
    native = [snaps[t][1][0, :2].swapaxes(1, 2) @ cases._basis() for t in (4, 5)]
    jac = chart.nodal(g)[:2, ..., 0]
    pairs = []
    effects = []
    for req in run.PANEL:
        tag = {"scheme": req[3], "sub": req[4]}
        d = folder / run.name(req)
        inputs.guard(d)
        v = np.fromfile(d / "final.f64", "<f8").reshape(audit.SHAPE)[0, :2, ..., 0]
        for label, j in [("mean", np.ones_like(jac)), ("weighted", jac)]:
            a, b, k0, k1 = [pair_mode(x, j) for x in (u, v, *native)]
            np.testing.assert_allclose(a, k0, rtol=0.0, atol=3.0e-15)
            if label == "mean":
                np.testing.assert_allclose(
                    score.norm_error(b, k1),
                    float(by_key[req[3], req[4]]["x01_rel_l2"]),
                    rtol=1.0e-10,
                )
                data = np.fromfile(d / "budget.f64", "<f8").reshape(budget.SHAPE)
                terms = contributions(a, b, k0, k1, budget.harmonic(data)[1:])
                effects.extend(tag | row for row in terms)
            for name, m, r in [("end", b, k1), ("increment", b - a, k1 - k0)]:
                pairs.append(comparison(tag | {"weights": label, "sample": name}, m, r))
    response.output(dest, {"pair": pairs, "channels": effects})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
