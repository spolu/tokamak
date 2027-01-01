"""Receipt-bound scoring for B dynamics and P diagnostics. No trajectory replay."""

import json
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.atlas import audit as atlas
from gyrofluid.buffer import diagnose, panel, probes, run, static
from gyrofluid.geometric.chart import nodal
from gyrofluid.inner import audit, dynamics, effect, feasibility, location
from gyrofluid.inner import reduce as earlier
from gyrofluid.kinetic.measure import SCALES
from gyrofluid.ladder.cases import MODES, verify
from gyrofluid.spatial import cases, score
from gyrofluid.spatial.score import require

REV = "e5a30b239b12875ec9d1a31a2a60ef4237a7b853"
PIN = "0efe11e6ee751104e28f297fe99972d674b4d5d918e46ffb31213cd1c3014860"


def archive(root, prior, inner, job):
    inputs.guard(root, prior, inner, job, Path(__file__).parent)
    return audit.checked(job, REV, PIN, run.PANEL, panel.prepare(root, prior, inner))


def extension(lane, old):
    """Exceeding an old refusal is distinct from completing a new run."""
    require(
        lane.req[:3] == old.req[:3] and lane.req[-1] == old.req[-1] and lane.times == old.times,
        "unpaired trajectories",
    )
    require(old.stop is not None and old.stop["cause"] == "roundtrip", "missing older stop")
    np.testing.assert_array_equal(lane.density[0], old.density[0])
    start = lane.req[2]
    result = dynamics.label(lane.req) | {
        "old_steps": old.it,
        "new_steps": lane.it,
        "old_us": earlier.timing(old, old.it),
        "new_us": earlier.timing(lane, lane.it),
        "past": int(lane.it > old.it),
        "extra_steps": lane.it - old.it,
    }
    common = []
    for i, (new, prev) in enumerate(zip(lane.density, old.density, strict=False)):
        k = MODES[lane.req[0]]
        require(lane.trace[i]["time_s"] == old.trace[i]["time_s"], "unpaired clocks")
        gain, cos = effect.compare(new, prev)
        a, b = score.mode(new, k), score.mode(prev, k)
        target = score.modal(a, b) if min(score.norm(a), score.norm(b)) > probes.RESOLVED else {}
        common.append(
            dynamics.label(lane.req)
            | {
                "frame": i + start,
                "time_us": lane.times[i] * 1.0e6,
                "physical": int(lane.full[i]),
                "old_physical": int(old.full[i]),
                "post_B": int(lane.trace[i]["touched"] > 0),
                "post_V": int(old.trace[i]["touched"] > 0),
                "rms_ratio": gain,
                "cosine": cos,
                "k": k,
                "amp_ratio": target.get("amplitude_ratio"),
                "mode_cosine": target.get("cosine"),
            }
        )
    return result, common


def probe_packet(lane, base, packets):
    req = lane.req
    given, _, clock = run.paths(req)
    cold = run.paths(base.req)[0]
    k, factor, sign = run.PROBES[req[:3]]
    metrics = panel.inspect(
        panel.decode(packets[str(cold)]), panel.decode(packets[str(given)]), k, factor, sign
    )
    require(run.clocks(req, packets[str(clock)]) == base.times[:4], "probe schedule")
    phi, prev = [np.fromfile(l.path / "origin.f64", "<f8") for l in (lane, base)]
    require(abs(phi - prev).max() < 1.0e-11, "initial probe charge")
    return (
        dynamics.label(req)
        | metrics
        | {"max_phi_V": abs(phi - prev).max() * 100, "k": k, "factor": factor, "sign": sign}
    )


def baseline(lane, snaps, reference):
    sid, _, tag, _, _ = lane.req
    out = {}
    for i, x in enumerate(lane.density):
        frame = tag + i
        target = snaps[frame][1][0, ..., 0] if i <= 1 else reference[frame][1][0] / SCALES[0]
        _, modes = dynamics.overlap(x, target)
        out[frame] = modes[MODES[sid] - 1] | {"time_us": 1e6 * lane.times[i]}
    return out


def alignment(lane, old, rows):
    """Locate power at each available autonomous cold frame only."""
    for i, a in enumerate(lane.density):
        v = location.characterize(a)
        ref = location.characterize(old[i])
        cosine = effect.compare(a, old[i])[1]
        rows.append(
            dynamics.label(lane.req)
            | {
                "frame": i,
                "time_us": lane.times[i] * 1.0e6,
                "physical": int(lane.full[i]),
                "signed_all": cosine,
            }
            | v
            | {"ref_" + k: q for k, q in ref.items()}
        )


def reduce(root, prior, old, inner, job, exe, dest):
    inputs.guard(root, prior, old, inner, job, exe, dest, Path(__file__).parent)
    folder, packet, receipts = archive(root, prior, inner, job)
    unbuffered, original, proof = audit.archive(root, prior, inner)
    control, _, _ = atlas.checked(root, prior, old)
    require(all(packet[key] == data for key, data in original.items()), "unmatched inputs")
    tables = {
        k: []
        for k in (
            "runs",
            "radial_stages",
            "outer_stages",
            "intervention",
            "examples",
            "parent",
            "modes",
            "density",
            "spectrum",
            "trace",
            "errors",
            "profiles",
            "stops",
            "controls",
            "growth",
            "onset",
            "feasibility",
            "extension",
            "overlap",
            "location",
            "admission",
            "phase",
            "declined",
        )
    }
    views = {}
    lanes = {}
    series = {}
    for sid in MODES:
        inputs.guard(root, folder)
        g, snaps = cases.load(root, sid, 24)
        _, (_, times, _), state, geometry = verify(root, sid)
        reference = {i: (times[i], state(i)[:9]) for i in range(2, 17)}
        cold = [
            snaps[i][1][0, ..., 0] if i <= 1 else reference[i][1][0] / SCALES[0] for i in range(17)
        ]
        ref_rms = {i: dynamics.spectrum(a)[2]["rms"] for i, a in enumerate(cold)}
        for req, r in receipts.items():
            if req[0] != sid:
                continue
            inputs.guard(folder, dest)
            lane = audit.lane(req, r, folder, packet, g, clocks=run.clocks, projection=static.check)
            lanes[req] = lane
            info = earlier.account(lane, tables)
            if lane.stop:
                tables["declined"].append(diagnose.failures(lane, nodal(g)[..., 0], exe))
                tables["feasibility"].extend(
                    dynamics.label(req) | v for v in feasibility.measure(lane, nodal(g)[..., 0])
                )
            if req[3] == "P":
                tables["admission"].append(
                    probe_packet(lane, lanes[sid, "cold", 0, "B", req[-1]], packet)
                )
                continue
            series[req], windows = earlier.snapshots(lane, snaps, reference, geometry, tables)
            views[run.name(req)] = info | {"windows": windows}
            if req[1] == "cold":
                tables["onset"].append(
                    dynamics.onset(req, {i: v["rms"] for i, v in series[req].items()}, ref_rms)
                )
                alignment(lane, cold, tables["location"])
            key = (*req[:3], "V", req[-1])
            other = audit.lane(key, proof[key], unbuffered, original, g)
            ext, common = extension(lane, other)
            tables["extension"].append(ext)
            tables["overlap"].extend(common)
        for start in run.previous.STARTS:
            if start[0] != sid:
                continue
            key = (*start, "G", 1000)
            parent = audit.lane(key, proof[key], unbuffered, original, g)
            checks = dynamics.control(parent, prior, control)
            tables["controls"].extend(checks)
            if start[1] != "radial":
                continue
            source = baseline(parent, snaps, reference)
            for sub in (1000, 2000):
                req = (*start, "B", sub)
                tables["growth"].extend(dynamics.compare(req, source, series[req], checks))
                require(all(c["ok"] for c in checks), "secondary phase needs exact old control")
                tables["phase"].extend(diagnose.phase(lanes[req], parent, reference, snaps))
    tables["paired"] = dynamics.summary(
        tables["runs"], tables["growth"], tables["onset"], candidate="B"
    )
    tables.update(probes.collect(lanes))
    require(
        len(lanes) == len(tables["runs"]) == 32
        and len(tables["admission"]) == 24
        and len(views) == len(tables["extension"]) == 8
        and len(tables["controls"]) == 21,
        "incomplete panel",
    )
    response.output(dest, {k: rows for k, rows in tables.items() if rows})
    with (dest / "lanes.json").open("x") as out:
        json.dump(views, out, allow_nan=False, sort_keys=True, separators=(",", ":"))


if __name__ == "__main__":
    import sys

    reduce(*map(Path, sys.argv[1:]))
