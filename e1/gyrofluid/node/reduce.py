"""Verify all four starts, two field maps and both timesteps. No new integrations."""

from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.buffer import reduce as buffered
from gyrofluid.buffer import static
from gyrofluid.buffer.probes import RESOLVED
from gyrofluid.inner import audit, dynamics
from gyrofluid.inner import reduce as earlier
from gyrofluid.kinetic.measure import SCALES
from gyrofluid.ladder.cases import MODES, verify
from gyrofluid.node import panel, run, waves
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import require
from gyrofluid.twist.reference import corners

REV = "9fdc788516d7faf0d771d9b25aae300260e617c8"
PIN = "c3986e9e12d9bcf1d41317ade7c9dfba9958e08800c14cbfbadd71d4c337ec11"


def unanimous(values):
    v = list(values)
    require(bool(v), "empty gate")
    return int(all(v)) if None not in v else None


def decision(tables):
    out = []
    for sid, arm, origin in run.STARTS:
        for scheme in run.ARMS:

            def selected(key, site=sid, rule=scheme, trial=arm):
                return [
                    r
                    for r in tables[key]
                    if r["run"] == site and r["scheme"] == rule and r.get("arm", trial) == trial
                ]

            lanes = selected("runs")
            require(sorted(r["sub"] for r in lanes) == list(waves.STEPS), "missing timestep")
            row = {
                "run": sid,
                "arm": arm,
                "origin": origin,
                "scheme": scheme,
                "completed": unanimous(r["status"] == "complete" for r in lanes),
                "survived": unanimous(r["physical_completion"] for r in lanes),
                "growth": None,
                "phase": None,
                "sensitivity": None,
                "recovered": None,
                "suppressed": None,
                "onset": None,
            }
            if arm == "cold":
                if scheme == "N":
                    row["suppressed"] = unanimous(
                        r["suppressed"] for r in tables["suppression"] if r["run"] == sid
                    )
                row["onset"] = unanimous(r["onset_physical"] for r in selected("onset"))
            else:
                rows = selected("growth")
                require(len(rows) == 6, "wrong growth panel")
                for name, key in [
                    ("growth", "amplitude"),
                    ("phase", "phase"),
                    ("sensitivity", "step_ok"),
                ]:
                    row[name] = unanimous(t[key] if t["physical"] else None for t in rows)
                row["recovered"] = unanimous(row[k] for k in ("growth", "phase", "sensitivity"))
            out.append(row)
    return out


def trajectory(lane, archive, snaps, geometry, tables):
    _, arm, first, _, _ = lane.req
    earlier.account(lane, tables)
    info, _ = earlier.snapshots(lane, snaps, archive, geometry, tables)
    ref = {}
    for f in range(first, run.LAST + 1):
        if f <= first + 1:
            t, state = snaps[f]
            ref[f] = t, state[0, ..., 0]
        else:
            t, state = archive[f]
            ref[f] = t, state[0] / SCALES[0]
    result, u = waves.evaluate(lane, ref)
    for f, r in result.items():
        np.testing.assert_allclose(
            [r[k] for k in ("rms", "amp", "ref_amp")],
            [info[f][k] for k in ("rms", "amp", "ref")],
            rtol=3e-13,
            atol=2e-15,
        )
        if r["cos"] is not None:
            np.testing.assert_allclose(r["cos"], info[f]["signed"], rtol=2e-12, atol=1.0e-14)
    tables["waves"].extend(result.values())
    if arm == "cold":
        cold = dynamics.onset(
            lane.req,
            {i: r["rms"] for i, r in result.items()},
            {i: dynamics.spectrum(a)[2]["rms"] for i, (_, a) in ref.items()},
        )
        final = result.get(run.LAST)
        cold["onset_physical"] = cold["onset_pass"] if final and final["full"] else None
        tables["onset"].append(cold)
        tables["returns"].append(waves.returns(lane.req, result))
    return result, u, ref


def reduce(root, prior, inner, buffer, job, dest):
    inputs.guard(root, prior, inner, buffer, job, dest, Path(__file__).parent)
    live = panel.prepare(root, prior, inner, buffer)
    folder, packet, receipts = audit.checked(job, REV, PIN, run.PANEL, live)
    old, data, proof = buffered.archive(root, prior, inner, buffer)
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
            "growth",
            "replication",
            "onset",
            "returns",
            "suppression",
        )
    }
    for sid in MODES:
        g, snaps = cases.load(root, sid, 24)
        _, (_, times, _), state, geometry = verify(root, sid)
        archive = {f: (times[f], state(f)[:9]) for f in range(2, run.LAST + 1)}
        for start in run.STARTS:
            if start[0] != sid:
                continue
            series = {}
            vectors = {}
            initial = None
            clocks = None
            for sub in waves.STEPS:
                for scheme in run.ARMS:
                    req = (*start, scheme, sub)
                    inputs.guard(folder / run.name(req), dest)
                    lane = audit.lane(
                        req,
                        receipts[req],
                        folder,
                        packet,
                        g,
                        clocks=run.clocks,
                        projection=static.check,
                        full_map=lambda raw, rule=scheme: corners(raw, rule),
                    )
                    if initial is None:
                        initial = lane.density[0]
                        clocks = lane.times
                    require(lane.times == clocks, "clock drift")
                    np.testing.assert_array_equal(initial, lane.density[0])
                    series[req], vectors[req], ref = trajectory(
                        lane, archive, snaps, geometry, tables
                    )
                if start[1] == "radial":
                    req = (*start, "B", sub)
                    b = audit.lane(req, proof[req], old, data, g, projection=static.check)
                    require(b.times == clocks, "changed historical clocks")
                    np.testing.assert_array_equal(initial, b.density[0])
                    series[req], vectors[req] = waves.evaluate(b, ref)
            if start[1] == "cold":
                tables["suppression"].extend(waves.cold(sid, series))
            else:
                growth, checks = waves.growth(start, series, vectors)
                tables["growth"].extend(growth)
                tables["replication"].extend(checks)
    tables["decisions"] = decision(tables)
    for r in tables["spectrum"]:
        if min(r["amp"], r["ref"]) <= RESOLVED:
            r.update(signed=None, coherence=None, angle_deg=None)
    expected = {
        "runs": 16,
        "growth": 24,
        "replication": 12,
        "suppression": 4,
        "returns": 8,
        "onset": 8,
        "decisions": 8,
    }
    require(all(len(tables[k]) == n for k, n in expected.items()), "incomplete accounting")
    n = sum(r["saved"] for r in tables["runs"])
    require(
        len(tables["waves"]) == n
        and len(tables["errors"]) == 6 * n
        and len(tables["spectrum"]) == 12 * n,
        "incomplete saves",
    )
    # Full ledgers are authenticated and reconciled but need not be copied to the report.
    for name in ("density", "radial_stages", "outer_stages", "modes"):
        del tables[name]
    response.output(dest, {key: v for key, v in tables.items() if v})


if __name__ == "__main__":
    import sys

    reduce(*map(Path, sys.argv[1:]))
