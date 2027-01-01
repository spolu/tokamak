"""Receipt-bound response ratios, placement and field reconstruction. Never integrate."""

from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.buffer import probes, static
from gyrofluid.buffer import reduce as earlier
from gyrofluid.buffer import run as source
from gyrofluid.inner import audit, dynamics
from gyrofluid.inner import reduce as ledger
from gyrofluid.ladder.cases import verify
from gyrofluid.spatial.score import require
from gyrofluid.twist import compare, fields, panel, reference, run

REV = "e03807746e83e89f90b3087e44d7821157215685"
PIN = "bb82853f644d2aa8e7dcc4c862e1d685d1f5f478923b64025848b3faad3e4747"


def extra(trials, k, f, g):
    """Use only sign pairs at actual common clocks. No classification at intermediate times."""
    plus, minus, cold = trials
    sid, _, _, arm, sub = plus.req
    ts = [fields.quarter_samples(t) for t in trials]
    intervals = []
    for i in range(9):
        available = all(i in t for t in ts[:2])
        q = {
            "run": sid,
            "scheme": arm,
            "k": k,
            "factor": f,
            "sub": sub,
            "quarter": i,
            "time_us": ledger.timing(cold, i * sub // 4),
            "available": int(available),
            "cold_available": int(i in ts[2]),
        }
        if available:
            _, r = probes.response(ts[0][i], ts[1][i], ts[2].get(i), k)
            if i == 0:
                seed = r["amp"]
            q.update(
                gain=r["amp"] / seed,
                share=r["share"],
                even_ratio=r["even_ratio"],
                x_peak=r["x_peak"],
                z_peak=r["z_peak"],
                ends=r["ends"],
            )
        else:
            q.update({key: None for key in intervals[0] if key not in q})
        intervals.append(q)
    solved = fields.signed(plus, minus, k, g)
    stamps = [
        {
            "run": sid,
            "scheme": arm,
            "k": k,
            "factor": f,
            "sub": sub,
            "frame": i,
            "time_us": plus.times[i] * 1.0e6,
        }
        | a
        for i, a in solved.items()
    ]
    return intervals, stamps


def control(root, prior, inner, buffer):
    """Re-authenticate the earlier signs and cold trajectories, not a table of gains."""
    folder, packet, receipts = earlier.archive(root, prior, inner, buffer)
    lanes = {}
    for sid in run.TARGET:
        g = verify(root, sid)[0]
        for req, r in receipts.items():
            if req[0] == sid and req[1] != "radial":
                lanes[req] = audit.lane(
                    req, r, folder, packet, g, clocks=source.clocks, projection=static.check
                )
    require(len(lanes) == 28, "previous control roster")
    return lanes


def cohorts(sid, lanes, archived, g, tables):
    responses, checks, margins = compare.pairs(sid, lanes, archived)
    tables["replication"].extend(checks)
    tables["responses"].extend(responses.values())
    tables["marginals"].extend(margins)
    for i in (1, 2):
        for key, entries in compare.contrasts(sid, i, responses).items():
            tables[key].extend(entries)
    for arm in run.ARMS:
        for k in (4, run.TARGET[sid]):
            for f, sub in compare.SETTINGS:
                trials = tuple(lanes[key] for key in compare.keys(sid, arm, k, f, sub))
                intervals, stats = extra(trials, k, f, g)
                for i in range(3):
                    main = responses[arm, k, f, sub, i]
                    point = intervals[4 * i]
                    require(
                        point["available"] == main["available"]
                        and point["gain"] == main["gain"]
                        and point["time_us"] == main["time_us"],
                        "off-clock diagnostic",
                    )
                tables["quarters"].extend(intervals)
                for row in stats:
                    row["usable"] = responses[arm, k, f, sub, row["frame"]]["usable"]
                tables["seam"].extend(stats)


def reduce(root, prior, inner, buffer, job, dest):
    inputs.guard(root, prior, inner, buffer, job, dest, Path(__file__).parent)
    packet = panel.prepare(root, prior, inner, buffer)
    folder, _, receipts = audit.checked(job, REV, PIN, run.PANEL, packet, members=run.outputs)
    archived = control(root, prior, inner, buffer)
    tables = {
        key: []
        for key in (
            "runs",
            "examples",
            "intervention",
            "parent",
            "modes",
            "stops",
            "radial_stages",
            "outer_stages",
            "trace",
            "field_check",
            "responses",
            "replication",
            "marginals",
            "ratios",
            "comparisons",
            "specificity",
            "receiver",
            "seam",
            "quarters",
        )
    }
    for sid in run.TARGET:
        g = verify(root, sid)[0]
        lanes = {}
        for req, r in receipts.items():
            if req[0] != sid:
                continue
            inputs.guard(dest, folder / run.name(req))
            lane = audit.lane(
                req,
                r,
                folder,
                packet,
                g,
                clocks=run.clocks,
                projection=static.check,
                compact_map=lambda raw, arm=req[3]: reference.corners(raw, arm),
            )
            lanes[req] = lane
            previous = archived[(*req[:3], "B" if req[1] == "cold" else "P", req[-1])]
            require(lane.times == previous.times[:3], "different intervals")
            np.testing.assert_array_equal(lane.density[0], previous.density[0])
            np.testing.assert_array_equal(lane.edge[0], previous.edge[0])
            ledger.account(lane, tables)
            tables["field_check"].extend(fields.verify(lane, g))
            for i, t in enumerate(lane.trace):
                tables["trace"].append(
                    dynamics.label(req)
                    | {
                        "frame": i,
                        "full": int(lane.full[i]),
                        "active": int(lane.active[i]),
                        "untouched_clean": int(probes.available(lane, i)),
                    }
                    | {k: t[k] for k in t.dtype.names}
                )
        cohorts(sid, lanes, archived, g, tables)
    require(
        len(tables["runs"]) == 196
        and len(tables["responses"]) == 252
        and len(tables["replication"]) == 24
        and len(tables["comparisons"]) == 72
        and len(tables["quarters"]) == 756
        and len(tables["receiver"]) == 12,
        "incomplete scoring",
    )
    # Full per-stage ledgers and subframe spectral samples are for private audits only.
    del tables["modes"], tables["radial_stages"], tables["outer_stages"]
    response.output(dest, {k: v for k, v in tables.items() if v})


if __name__ == "__main__":
    import sys

    reduce(*map(Path, sys.argv[1:]))
