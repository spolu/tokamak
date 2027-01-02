"""Authenticate the full frozen panel. Score two rings and close every complete budget."""

import json
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.buffer import static
from gyrofluid.flux import budget, origin, panel, run, score
from gyrofluid.inner import audit, dynamics
from gyrofluid.inner import reduce as earlier
from gyrofluid.inner.run import digest
from gyrofluid.ladder.cases import verify
from gyrofluid.node import waves
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import require
from gyrofluid.twist.reference import corners

REV = "13393b04ec162a3def85e3e0525ae0b4d89c247b"
PIN = "9a5ecb1eba1521b211c74df060c9f0c324da99e4c101a8b3b7f6c55e3790a373"


def field(raw):
    return corners(raw, "N")


def paired_reference(folder, packet, g, clocks):
    ref = {}
    for sub in score.STEPS:
        req = (*run.STARTS[0], "N", sub)
        folder0 = folder / run.name(req)
        inputs.guard(folder0)
        record = json.loads((folder0 / "receipt.json").read_bytes())
        previous = audit.lane(
            req, record, folder, packet, g, projection=static.check, full_map=field
        )
        require(
            previous.full[1] and previous.trace[1]["touched"] == 0 and previous.times[:2] == clocks,
            "invalid archived N",
        )
        ref[sub] = previous.density[:2]
    return ref


def decision_data(lane, bins, archived, refs, tables):
    tag = dynamics.label(lane.req)
    _, _, first, s, sub = lane.req
    np.testing.assert_array_equal(lane.density[0], archived[0])
    saves, vectors = waves.evaluate(lane, refs)
    tables["waves"].extend(saves.values())
    if lane.receipt["exit"]:
        return None
    require(
        digest(lane.path / "handoff.f64") == digest(lane.path / "final.f64"),
        "changed handoff",
    )
    end = first + 1
    k0, k1 = [score.mode(refs[t][1]) for t in (first, end)]
    u, v = vectors[first], vectors[end]
    info = score.endpoint(u, v, k0, k1, score.mode(archived[1]))
    h = bins[1:].sum(0)
    closure = budget.closure(u[:2], v[:2], h)
    row = (
        tag
        | {
            "full": int(lane.full[1]),
            "active": int(lane.active[1]),
            "touched": lane.inner["touched"],
            "pattern_cosine": saves[end]["whole"],
        }
        | info
        | closure
    )
    tables["scores"].append(row)
    np.testing.assert_allclose(
        [row["gain"], row["cosine"]], [saves[end]["gain"], saves[end]["cos"]], atol=1.0e-12
    )
    split = None
    if score.eligible(row):
        projected, times, split = budget.profile(u[:2], v[:2], (k1 - k0)[:2], bins)
        tables["terms"].extend(tag | item for item in projected)
        for item in times:
            j = item["tenth"]
            clock = audit.seconds(lane.times, j * sub // 10, sub)
            tables["progress"].append(tag | {"time_us": clock * 1.0e6} | item)
    return (s, sub), v, h, split


def contrasts(tables, vectors, terms, splits, target):
    rows = tables["scores"]
    tables["decisions"], tables["interactions"] = score.compare(rows, vectors)
    for row in rows:
        s, sub = row["scheme"], row["sub"]
        key = s, sub
        if splits[key] is None:
            continue
        change = [None] * 51
        if row["paired"]:
            ref = "N", sub
            change = budget.improvement(
                vectors[key][:2], vectors[ref][:2], target[:2], terms[key], terms[ref]
            )
        for i, value in enumerate(splits[key]):
            tables["effects"].append(
                {"scheme": s, "sub": sub}
                | budget.label(i)
                | {"pair_share_change": value, "squared_error_decrease": change[i]}
            )


def reduce(root, prior, inner, buffer, node, job, dest):
    inputs.guard(root, prior, inner, buffer, node, job, dest, Path(__file__).parent)
    old, live = panel.archive(root, prior, inner, buffer, node)
    folder, packet, receipts = audit.checked(job, REV, PIN, run.PANEL, live, members=run.outputs)
    sid, _, start = run.STARTS[0]
    g, snaps = cases.load(root, sid, 24)
    geometry = verify(root, sid)[3]
    refs = {f: (snaps[f][0], snaps[f][1][0, ..., 0]) for f in (start, start + 1)}
    clocks = [r[0] for r in refs.values()]
    archive = paired_reference(old, packet, g, clocks)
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
            "effects",
            "origin",
        )
    }
    initial = np.frombuffer(
        packet[str(run.paths(run.STARTS[0])[0])], "<f8", offset=36 * 16 * 20 * 8
    ).reshape(2, 36, 16, 24, 8, 6)
    vectors, terms, splits = {}, {}, {}
    for req in run.PANEL:
        inputs.guard(folder / run.name(req), dest)
        lane = audit.lane(
            req,
            receipts[req],
            folder,
            packet,
            g,
            clocks=run.clocks,
            projection=static.check,
            full_map=field,
        )
        require(lane.times == clocks, "replay clocks")
        earlier.account(lane, tables)
        earlier.snapshots(lane, snaps, {}, geometry, tables)
        bins = budget.read(lane)
        origin_phi = np.fromfile(lane.path / "origin.f64", "<f8").reshape(36, 16, 24, 8)
        rhs = np.fromfile(lane.path / "budget.f64", "<f8", count=np.prod(budget.SHAPE[1:])).reshape(
            budget.SHAPE[1:]
        )
        rows = origin.check(g, initial, origin_phi, rhs, req[3])
        tables["origin"].extend(dynamics.label(req) | r for r in rows)
        result = decision_data(lane, bins, archive[req[-1]], refs, tables)
        if result is not None:
            key, v, h, split = result
            vectors[key] = v
            terms[key] = h
            splits[key] = split
    contrasts(tables, vectors, terms, splits, score.mode(refs[start + 1][1]))
    n = sum(row["saved"] for row in tables["runs"])
    count = sum(score.eligible(row) for row in tables["scores"])
    expected = {
        "runs": 16,
        "waves": n,
        "trace": n,
        "spectrum": 12 * n,
        "errors": 6 * n,
        "scores": n - 16,
        "origin": 16 * 30,
        "terms": count * 102,
        "progress": count * 10,
        "effects": count * 51,
        "decisions": 8,
        "interactions": 4,
    }
    require(all(len(tables[k]) == v for k, v in expected.items()), "incomplete accounting")
    for row in tables["spectrum"]:
        if min(row["amp"], row["ref"]) <= score.RESOLVED:
            row.update(signed=None, coherence=None, angle_deg=None)
    for name in ("density", "radial_stages", "outer_stages", "modes"):
        del tables[name]
    response.output(dest, {key: rows for key, rows in tables.items() if rows})


if __name__ == "__main__":
    import sys

    reduce(*map(Path, sys.argv[1:]))
