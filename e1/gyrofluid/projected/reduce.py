"""Authenticated analysis for the projected-field panel. Never advances a state."""

import json
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.buffer import static
from gyrofluid.flux.score import RESOLVED
from gyrofluid.geometric import chart
from gyrofluid.inner import audit, dynamics
from gyrofluid.inner import reduce as shared
from gyrofluid.ladder.cases import verify
from gyrofluid.node import waves
from gyrofluid.projected import budget, field, panel, probe, reference, run, score
from gyrofluid.slope import resolve
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import require

REV = "92f6253e1d812a797c9d54ce686905beff8c485f"
PIN = "6addf7e589418ba51b9b8cd1d51d749ef34dfc4e0381cff4618b6e3efc3dbed0"


def lane(req, folder, packet, g, receipt=None):
    path = folder / run.name(req)
    inputs.guard(path)
    if receipt is None:
        receipt = json.loads((path / "receipt.json").read_bytes())

    def mapper(raw):
        return reference.corners(raw, req[3])

    options = {"full_map": mapper} if req[:3] == run.RADIAL else {"compact_map": mapper}
    return audit.lane(
        req, receipt, folder, packet, g, clocks=run.clocks, projection=static.check, **options
    )


def final(item):
    inputs.guard(item.path)
    require(
        item.receipt["exit"] == 0
        and run.base.digest(item.path / "handoff.f64") == run.base.digest(item.path / "final.f64"),
        "handoff discrepancy",
    )
    return np.fromfile(item.path / "final.f64", "<f8").reshape(audit.SHAPE)


def prior_controls(old, previous, packet, g):
    original = {}
    controls = {}
    for req in run.PANEL:
        if req[3] != "N":
            continue
        if req[:3] == run.RADIAL:
            item = lane(req, old, packet, g)
            if item.full[1] and item.active[1] and not item.inner["touched"]:
                original[req[-1]] = score.polynomial(final(item)[0, ..., 0])
        else:
            controls[req] = lane(req, previous, packet, g)
    return original, controls


def measure(measured, packet, g, snaps, archive, tables):
    refs = {f: (snaps[f][0], snaps[f][1][0, ..., 0]) for f in (4, 5)}
    clocks = [r[0] for r in refs.values()]
    native = [score.native(snaps[f][1]) for f in refs]
    geo = chart.nodal(g)
    target = {f: field.measured(g, snaps[f][1]) for f in refs}
    initial = np.frombuffer(
        packet[str(run.paths(run.RADIAL)[0])], "<f8", offset=36 * 16 * 20 * 8
    ).reshape(2, 36, 16, 24, 8, 6)
    seed = score.polynomial(initial[0, ..., 0])
    np.testing.assert_allclose(seed, native[0], rtol=0.0, atol=1.0e-14)
    for f, truth in zip(refs, native, strict=True):
        for key, row in resolve.radial(
            {"scheme": "kinetic", "sub": 0, "frame": f}, truth[:2], truth[:2]
        ):
            tables[key].append(row)
    states = {}
    books = {}
    good = {}
    for req, item in measured.items():
        arm, sub = req[3:]
        key = (arm, sub)
        tag = {"scheme": arm, "sub": sub}
        require(item.times == clocks, "kinetic clock mismatch")
        rows, vectors = waves.evaluate(item, refs)
        tables["waves"].extend(rows.values())
        start = np.fromfile(item.path / "origin.f64", "<f8").reshape(audit.SHAPE[1:-1])
        field.inputs(
            tag | {"frame": 4},
            geo,
            initial[0, ..., 0],
            initial[1, ..., 0],
            start,
            target[4],
            tables,
        )
        poly, mat, stats = reference.load(
            item.path, sub, item.it, item.stop["stage"] if item.stop else 0, g, initial, start
        )
        tables["balance"].append(tag | stats)
        if item.receipt["exit"]:
            continue
        end = final(item)
        phi = np.fromfile(item.path / "potential.f64", "<f8").reshape(start.shape)
        field.inputs(
            tag | {"frame": 5}, geo, end[0, ..., 0], end[1, ..., 0], phi, target[5], tables
        )
        states[key] = score.polynomial(end[0, ..., 0])
        books[key] = poly, mat
        np.testing.assert_allclose(seed[..., 0], vectors[4], atol=1e-14, rtol=0.0)
        np.testing.assert_allclose(states[key][..., 0], vectors[5], atol=1e-14, rtol=0.0)
    for key, end in states.items():
        arm, sub = key
        item = measured[(*run.RADIAL, arm, sub)]
        tag = {"scheme": arm, "sub": sub, "frame": 5}
        closure = score.closure(books[key][0], (end - seed)[:2])
        tables["closure"].append(tag | closure)
        row = score.snapshot(
            tag, seed, end, native, states.get(("N", sub)), archive.get(sub), tables
        )
        row.update(
            full=int(item.full[1]),
            active=int(item.active[1]),
            touched=item.inner["touched"],
            closed=closure["closed"],
        )
        good[key] = score.eligible(row)
        row["eligible"] = int(good[key])
        tables["scores"].append(row)
    tables["contrasts"], tables["decisions"] = score.compare(tables["scores"], states)
    paired = tables["decisions"][0]["paired"]
    budget.measure(states, books, clocks, good, paired, seed, native, tables)
    n = len(states)
    panels = sum(good.values()) + 2 * paired
    counts = {
        "closure": n,
        "scores": n,
        "modes": 20 * n,
        "balance": 4,
        "waves": n + 4,
        "contrasts": 2,
        "decisions": 2,
        "terms": 120 * panels,
        "processes": 2 * (len(budget.GROUPS) + 1) * panels,
        "coupling": 32 * panels,
        "history": 11 * sum(good.values()),
        "shape": 22 * sum(good.values()),
        "allocations": 8 * len(budget.GROUPS) * sum(good.values()),
        "bins": 20 * len(budget.GROUPS) * sum(good.values()),
        "links": 2 * panels,
        "radial": 2 * (n + 2),
        "faces": 14 * (n + 2),
        "fields": 39 * (n + 4),
        "split": 6 * (n + 4),
        "charge": 3 * (n + 4),
    }
    require(all(len(tables[k]) == v for k, v in counts.items()), "incomplete mode analysis")


def reduce(root, prior, inner, buffer, node, flux, drift, slope, twist, job, dest):
    inputs.guard(
        root,
        prior,
        inner,
        buffer,
        node,
        flux,
        drift,
        slope,
        twist,
        job,
        dest,
        Path(__file__).parent,
    )
    original, previous, live = panel.archive(
        root, prior, inner, buffer, node, flux, drift, slope, twist
    )
    folder, packet, receipts = audit.checked(job, REV, PIN, run.PANEL, live, layout=run.layout)
    g, snaps = cases.load(root, run.RADIAL[0], 24)
    geometry = verify(root, run.RADIAL[0])[3]
    archive, controls = prior_controls(original, previous, packet, g)
    keys = (
        "runs examples intervention parent modes density spectrum trace errors profiles stops radial_stages outer_stages "
        "waves scores balance history terms processes shape allocations bins coupling links changes radial faces closure probes guard "
        "quarters probe_checks fields split charge probe_trace"
    )
    tables = {key: [] for key in keys.split()}
    measured = {}
    probes = {}
    for req, receipt in receipts.items():
        inputs.guard(dest, folder / run.name(req))
        item = lane(req, folder, packet, g, receipt)
        shared.account(item, tables)
        if req[:3] == run.RADIAL:
            measured[req] = item
            shared.snapshots(item, snaps, {}, geometry, tables)
        else:
            probes[req] = item
            control = controls[(*req[:3], "N", req[-1])]
            require(control.times == item.times, "different historical clock")
            np.testing.assert_array_equal(item.density[0], control.density[0])
            tables["probe_checks"].append(probe.verify(item, g))
            for i, t in enumerate(item.trace):
                tables["probe_trace"].append(
                    dynamics.label(req)
                    | {"frame": i, "full": int(item.full[i]), "active": int(item.active[i])}
                    | {k: t[k] for k in t.dtype.names}
                )
    for k in ("modes", "density", "radial_stages", "outer_stages"):
        del tables[k]
    tables["modes"] = []
    measure(measured, packet, g, snaps, archive, tables)
    probe.measure(probes, controls, tables)
    require(
        len(tables["runs"]) == 20
        and len(tables["probes"]) == 12
        and len(tables["guard"]) == 2
        and len(tables["probe_checks"]) == 16,
        "incomplete panel",
    )
    for row in tables["spectrum"]:
        if min(row["amp"], row["ref"]) <= RESOLVED:
            row.update(signed=None, coherence=None, angle_deg=None)
    response.output(dest, {key: rows for key, rows in tables.items() if rows})


if __name__ == "__main__":
    import sys

    reduce(*map(Path, sys.argv[1:]))
