"""Authenticated inputs, clocks, autonomous trajectories and first-interface tests."""

import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.buffer import static
from gyrofluid.flux.score import RESOLVED
from gyrofluid.geometric import chart
from gyrofluid.inner import audit, dynamics
from gyrofluid.inner import reduce as shared
from gyrofluid.ladder.cases import verify
from gyrofluid.mixing import decisions, load, panel, power, reference, run, visible
from gyrofluid.node import waves
from gyrofluid.projected import budget, exchange, probe, score, shape, sign
from gyrofluid.projected import reduce as projected
from gyrofluid.projected import reference as mapping
from gyrofluid.slope import ledger, resolve
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import require

REV = "13ada8586a169cadd31fa019fe8ee5f2265134f0"
PIN = "b14d8dfc55b0df4472a3a0f46941a4faf9aab92e339d2f2db9dd1ae8b9ae302c"


def lane(req, receipt, folder, packet, g):
    def mapper(raw):
        return mapping.corners(raw, run.field(req[3]))

    option = "full_map" if req[:3] == run.RADIAL else "compact_map"
    return audit.lane(
        req,
        receipt,
        folder,
        packet,
        g,
        clocks=run.clocks,
        projection=static.check,
        **{option: mapper},
    )


def controls(old, packet, g):
    measured = {}
    signed = {}
    for req in run.old.PANEL:
        item = projected.lane(req, old, packet, g)
        if req[:3] == run.RADIAL:
            if item.full[1] and item.active[1] and not item.inner["touched"]:
                measured[req[3:]] = score.polynomial(projected.final(item)[0, ..., 0])
        else:
            signed[req] = item
    return measured, signed


def native(geo, snaps, tables):
    measured = {}
    for frame in (4, 5):
        dg = snaps[frame][1]
        tag = {"scheme": "kinetic", "sub": 0, "frame": frame}
        coeff = score.native(dg)
        n, phi = dg[[0, 8]].swapaxes(2, 3) @ mapping.BASIS
        measured[frame] = coeff, phi
        for k, r in resolve.radial(tag, coeff[:2], coeff[:2]):
            tables[k].append(r)
        exchange.instantaneous(tag, geo, n, phi, coeff, tables)
    return measured


def measure(measured, packet, g, snaps, archive, tables):
    refs = {f: (snaps[f][0], snaps[f][1][0, ..., 0]) for f in (4, 5)}
    clocks = [r[0] for r in refs.values()]
    geo = chart.nodal(g)
    kinetic = native(geo, snaps, tables)
    truth = [kinetic[f][0] for f in (4, 5)]
    initial = np.frombuffer(
        packet[str(run.paths(run.RADIAL)[0])], "<f8", offset=36 * 16 * 20 * 8
    ).reshape(2, 36, 16, 24, 8, 6)
    seed = score.polynomial(initial[0, ..., 0])
    np.testing.assert_allclose(seed, truth[0], rtol=0.0, atol=1.0e-14)

    def harmonics(state):
        n = state[0, :2, ..., 0]
        return {"density": ledger.harmonic(n), "charge": ledger.harmonic(state[1, :2, ..., 0] - n)}

    target = snaps[5][1][:2, :2].swapaxes(2, 3) @ mapping.BASIS
    reference_modes = {
        "density": ledger.harmonic(target[0]),
        "charge": ledger.harmonic(target[1] - target[0]),
    }
    full_modes = {}
    states = {}
    books = {}
    good = {}
    for req, item in measured.items():
        arm, sub = key = req[3:]
        tag = {"scheme": arm, "sub": sub}
        require(item.times == clocks, "kinetic clock mismatch")
        rows, vectors = waves.evaluate(item, refs)
        tables["waves"].extend(rows.values())
        start = np.fromfile(item.path / "origin.f64", "<f8").reshape(audit.SHAPE[1:-1])
        *book, stats = reference.load(
            item.path, arm, sub, item.it, item.stop["stage"] if item.stop else 0, g, initial, start
        )
        tables["balance"].append(tag | stats)
        books[key] = book
        load.origin(geo, book[1][0], seed, start)
        origin = tag | {"frame": 4}
        power.snapshot(origin, geo, initial, start, seed, tables)
        exchange.instantaneous(origin, geo, initial[0, ..., 0], start, seed, tables)
        np.testing.assert_allclose(seed[..., 0], vectors[4], atol=1e-14, rtol=0.0)
        if item.receipt["exit"]:
            continue
        end = projected.final(item)
        phi = np.fromfile(item.path / "potential.f64", "<f8").reshape(start.shape)
        states[key] = score.polynomial(end[0, ..., 0])
        full_modes[key] = harmonics(end)
        np.testing.assert_allclose(states[key][..., 0], vectors[5], atol=1e-14, rtol=0.0)
        final = tag | {"frame": 5}
        power.snapshot(final, geo, end, phi, states[key], tables)
        exchange.instantaneous(final, geo, end[0, ..., 0], phi, states[key], tables)
        sign.cross(final, geo, (states[key], phi), kinetic[5], tables)
    for key, end in states.items():
        arm, sub = key
        item = measured[(*run.RADIAL, arm, sub)]
        tag = {"scheme": arm, "sub": sub, "frame": 5}
        closure = score.closure(books[key][0], (end - seed)[:2])
        tables["closure"].append(tag | closure)
        before = len(tables["modes"])
        row = score.snapshot(
            tag, seed, end, truth, states.get(("P", sub)), archive.get(key), tables
        )
        if arm in "NP":
            row["replicated"] = decisions.historical(tables["modes"][before:])
        row.update(
            full=int(item.full[1]),
            active=int(item.active[1]),
            touched=item.inner["touched"],
            closed=closure["closed"],
        )
        good[key] = score.eligible(row)
        row["eligible"] = int(good[key])
        tables["scores"].append(row)
    tables["contrasts"], tables["decisions"] = decisions.paired(tables["scores"], states)
    for (arm, sub), end in states.items():
        if not good[arm, sub]:
            continue
        tag = {"scheme": arm, "sub": sub}
        book = books[arm, sub]
        poly, mat, _, act, forces = book
        power.intervals(tag, geo, seed, end, initial, poly, act, forces, tables)
        tables["history"].extend(budget.trace(tag, seed, clocks, poly))
        shape.allocate(tag, seed, poly, power.GROUPS, tables)
        p = states.get(("P", sub)) if good.get(("P", sub)) else None
        budget.integrated(tag, poly, mat, truth, end, p, tables)
        if arm in "XM" and p is not None:
            old = books["P", sub]
            power.paths(tag, geo, p, end, old, book, truth[1], tables)
            budget.integrated(
                tag | {"scheme": arm + "-P"}, poly - old[0], mat - old[1], truth, end, p, tables
            )
    visible.trajectory(geo, harmonics(initial), reference_modes, full_modes, books, good, tables)
    load.measure(geo, seed, states, books, good, tables)
    n = len(states)
    clean = sum(good.values())
    require(
        len(tables["balance"]) == 8
        and len(tables["modes"]) == 20 * n
        and len(tables["power"]) == clean * 11 * (len(power.GROUPS) + 1)
        and len(tables["changes"]) == 11 * clean
        and len(tables["instant"]) == 7 * (8 + n)
        and len(tables["history"]) == 11 * clean
        and len(tables["contrasts"]) == len(tables["decisions"]) == 4,
        "incomplete panel",
    )


def reduce(root, prior, inner, buffer, node, flux, drift, slope, twist, project, job, dest):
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
        project,
        job,
        dest,
        Path(__file__).parent,
    )
    old, live = panel.archive(root, prior, inner, buffer, node, flux, drift, slope, twist, project)
    folder, packet, receipts = audit.checked(job, REV, PIN, run.PANEL, live, layout=run.layout)
    g, snaps = cases.load(root, run.RADIAL[0], 24)
    geometry = verify(root, run.RADIAL[0])[3]
    archive, previous = controls(old, packet, g)
    tables = defaultdict(list)
    measured = {}
    probes = {}
    for req, receipt in receipts.items():
        inputs.guard(dest, folder / run.name(req))
        item = lane(req, receipt, folder, packet, g)
        shared.account(item, tables)
        if req[:3] == run.RADIAL:
            measured[req] = item
            shared.snapshots(item, snaps, {}, geometry, tables)
        else:
            probes[req] = item
            control = previous[(*req[:3], run.field(req[3]), req[-1])]
            require(control.times == item.times, "different historical clock")
            np.testing.assert_array_equal(item.density[0], control.density[0])
            (calls,) = re.findall(
                r"^JUMP_CALLS (\d+)$", (item.path / "run.log").read_text(), re.MULTILINE
            )
            require(
                int(calls) == 3 * item.it + (item.stop["stage"] if item.stop else 0),
                "compact stages",
            )
            tables["probe_checks"].append(
                probe.verify(item, g, field_map=run.field(req[3])) | {"calls": int(calls)}
            )
            for i, t in enumerate(item.trace):
                tables["probe_trace"].append(
                    dynamics.label(req)
                    | {"frame": i, "full": int(item.full[i]), "active": int(item.active[i])}
                    | {k: t[k] for k in t.dtype.names}
                )
    for k in ("modes", "density", "radial_stages", "outer_stages"):
        del tables[k]
    measure(measured, packet, g, snaps, archive, tables)
    decisions.signed(probes, previous, tables)
    require(
        len(tables["runs"]) == 40
        and len(tables["probes"]) == 24
        and len(tables["guard"]) == 8
        and len(tables["probe_checks"]) == 32,
        "incomplete panel",
    )
    for row in tables["spectrum"]:
        if min(row["amp"], row["ref"]) <= RESOLVED:
            row.update(signed=None, coherence=None, angle_deg=None)
    response.output(dest, {key: rows for key, rows in tables.items() if rows})


if __name__ == "__main__":
    import sys

    reduce(*map(Path, sys.argv[1:]))
