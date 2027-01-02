"""Verify the frozen drift panel and compare the two-cell wave with matched observations."""

import json
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.buffer import static
from gyrofluid.drift import panel, phase, run, transport
from gyrofluid.flux import budget, score
from gyrofluid.flux import reduce as previous
from gyrofluid.flux import run as prior_run
from gyrofluid.inner import audit, dynamics
from gyrofluid.inner import reduce as inner_tables
from gyrofluid.ladder.cases import verify
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import require

REV = "925f33c0e45496744f350fb594a15ed8b667e55f"
PIN = "c6e51a8c8681da2a31f13f3ef267e4e76814510a8f52b44f5fd3a8cc7668695e"


def lane(req, folder, receipt, packet, g, clocks, schedule):
    inputs.guard(folder / run.name(req))
    item = audit.lane(
        req,
        receipt,
        folder,
        packet,
        g,
        clocks=schedule,
        projection=static.check,
        full_map=previous.field,
    )
    require(item.times == clocks, "replay clocks")
    return item


def archived(folder, packet, g, clocks):
    results = {}
    for sub in phase.STEPS:
        req = (*run.STARTS[0], "N", sub)
        d = folder / run.name(req)
        inputs.guard(d)
        record = json.loads((d / "receipt.json").read_bytes())
        old = lane(req, folder, record, packet, g, clocks, prior_run.clocks)
        require(old.full[1] and not old.inner["touched"], "ineligible reference")
        results[sub] = old.density
    return results


def reduce(root, prior, inner, buffer, node, flux, job, dest):
    inputs.guard(root, prior, inner, buffer, node, flux, job, dest, Path(__file__).parent)
    old, live = panel.archive(root, prior, inner, buffer, node, flux)
    folder, packet, receipts = audit.checked(job, REV, PIN, run.PANEL, live, members=run.outputs)
    sid, _, t0 = run.STARTS[0]
    g, snaps = cases.load(root, sid, 24)
    geometry = verify(root, sid)[3]
    refs = {f: (snaps[f][0], snaps[f][1][0, ..., 0]) for f in (t0, t0 + 1)}
    clocks = [r[0] for r in refs.values()]
    target = [score.mode(r[1]) for r in refs.values()]
    pairs = [v[:2] for v in target]
    baseline = archived(old, packet, g, clocks)
    tables = {
        key: []
        for key in (
            "runs",
            "examples",
            "intervention",
            "parent",
            "modes",
            "density",
            "spectrum",
            "trace",
            "errors",
            "profiles",
            "stops",
            "radial_stages",
            "outer_stages",
            "waves",
            "scores",
            "terms",
            "progress",
            "balance",
            "channels",
            "history",
            "stencil",
            "velocity",
        )
    }
    initial = np.frombuffer(
        packet[str(run.paths(run.STARTS[0])[0])], "<f8", offset=36 * 16 * 20 * 8
    ).reshape(2, 36, 16, 24, 8, 6)
    vectors = {}
    for req in run.PANEL:
        inputs.guard(dest)
        item = lane(req, folder, receipts[req], packet, g, clocks, run.clocks)
        tag = dynamics.label(req)
        inner_tables.account(item, tables)
        inner_tables.snapshots(item, snaps, {}, geometry, tables)
        bins = budget.read(item)
        split, stats = transport.check(item, g, initial, bins)
        tables["balance"].append(tag | stats)
        transport.snapshots(item, g, initial, snaps, tables)
        archive = baseline[req[-1]]
        result = previous.decision_data(item, bins, archive, refs, tables)
        if result is None:
            continue
        key, v, _, _ = result
        vectors[key] = v
        row = tables["scores"][-1]
        phase.channels(row, v, target[1], score.mode(archive[1]))
        if phase.eligible(row):
            a = score.mode(item.density[0])[:2]
            tables["channels"].extend(
                transport.charges(tag, a, v[:2], pairs[1] - pairs[0], bins, split)
            )
            tables["history"].extend(
                transport.history(tag, a, v[:2], pairs, bins, item.times, req[-1])
            )
    tables["decisions"], tables["responses"] = phase.endpoints(tables["scores"], vectors)
    n = sum(row["saved"] for row in tables["runs"])
    ok = sum(phase.eligible(r) for r in tables["scores"])
    old_ok = sum(score.eligible(r) for r in tables["scores"])
    expected = {
        "runs": 16,
        "balance": 16,
        "waves": n,
        "trace": n,
        "spectrum": 12 * n,
        "errors": 6 * n,
        "scores": n - 16,
        "terms": 102 * old_ok,
        "channels": 55 * ok,
        "history": 11 * ok,
        "progress": 10 * old_ok,
        "stencil": 8 * n,
        "velocity": 5 * n,
        "decisions": 8,
        "responses": 8,
    }
    require(all(len(tables[k]) == m for k, m in expected.items()), "incomplete panel")
    for row in tables["spectrum"]:
        if min(row["amp"], row["ref"]) <= score.RESOLVED:
            row.update(signed=None, coherence=None, angle_deg=None)
    for name in ("density", "radial_stages", "outer_stages", "modes", "progress"):
        del tables[name]
    response.output(dest, {key: rows for key, rows in tables.items() if rows})


if __name__ == "__main__":
    import sys

    reduce(*map(Path, sys.argv[1:]))
