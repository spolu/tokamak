"""Reduce all twelve trials, including unpaired endpoints and censored prefixes."""

import json
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.atlas import audit as previous
from gyrofluid.atlas import overlay
from gyrofluid.atlas.reduce import compare as radial_errors
from gyrofluid.geometric import chart
from gyrofluid.inner import audit, dynamics, feasibility, run, static
from gyrofluid.kinetic.measure import SCALES
from gyrofluid.ladder.cases import MODES, verify
from gyrofluid.positive.oracle import positive
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import require


def timing(lane, step):
    if step is None:
        return None
    return 1e6 * audit.seconds(lane.times, int(step), lane.req[-1])


def snapshots(lane, snaps, archive, geometry, tables):
    sid, _arm, first, _, sub = lane.req
    tag = dynamics.label(lane.req)
    target = MODES[sid]
    result = {}
    windows = []
    for i, (r, a, ok, active) in enumerate(
        zip(lane.trace, lane.density, lane.full, lane.active, strict=True)
    ):
        frame = first + i
        if i <= 1:
            time, dg = snaps[frame]
            source = "replay"
            ref = dg[..., 0] * SCALES[:, None, None, None]
            ref_density = dg[0, ..., 0]
        else:
            time, ref = archive[frame]
            source = "archive"
            ref_density = ref[0] / SCALES[0]
        require(time == r["time_s"] == lane.times[i], "unmatched clock")
        meta = tag | {
            "frame": frame,
            "source": source,
            "time_us": time * 1e6,
            "physical": int(ok),
            "active": int(active),
        }
        spec, modes = dynamics.overlap(a, ref_density)
        np.testing.assert_allclose(spec["rms"], r["ne_rms"], atol=2.0e-15, rtol=2.0e-13)
        for k in (7, 11):
            mode = lane.modes[(lane.modes["step"] == i * sub) & (lane.modes["k"] == k)]
            require(len(mode) == 1, "missing mode")
            np.testing.assert_allclose(mode[0]["ne"], modes[k - 1]["amp"], rtol=2e-12, atol=2e-15)
        result[frame] = meta | modes[target - 1] | spec
        v = static.E @ lane.edge[i]
        details = {
            "x0_bad_vertices": int((~positive(v)).sum()),
            "x0_min_vertex_n": v[..., 0].min(),
            "x0_min_gauss_n": lane.edge[i, ..., 0].min(),
            "x0_min_vertex_P": v[..., 3].min(),
        }
        tables["density"].append(result[frame] | details)
        tables["spectrum"].extend(meta | q for q in modes)
        tables["trace"].append(meta | {k: r[k] for k in r.dtype.names})
        label = f"Replay frame {frame}" if i <= 1 else f"Frame {frame}"
        w = overlay.window(
            label, [time], ref[None], overlay.plane(lane.cuts[i : i + 1]), geometry, ok
        )
        windows.append(w)
        for row in radial_errors(w):
            both = (row["ref_x12"], row["model_x12"])
            tables["profiles"].append(
                meta | row | {"model_bad": sum(w["bad_model"]), "ref_bad": sum(w["bad_ref"])}
            )
            tables["errors"].append(
                meta
                | {
                    "metric": row["metric"],
                    "support": row["support"],
                    "relative_l1": row["relative_l1"],
                    "ref_sign_x12": int(np.sign(both[0])) if both[0] is not None else None,
                    "model_sign_x12": int(np.sign(both[1])) if both[1] is not None else None,
                }
            )
    return result, windows


def account(lane, tables):
    tag = dynamics.label(lane.req)
    code = lane.receipt["exit"]
    trace = lane.trace
    end = timing(lane, lane.it)
    disposition = {0: "complete", 3: "stopped", 4: "timeout"}[code]
    inner, other = lane.inner, lane.parent
    full = bool(lane.full[-1] and not other["corner"])
    active = bool(lane.active[-1] and not other["active"])
    mw = [np.diff(trace["heat_" + s]) / np.diff(trace["time_s"]) / 1e6 for s in ("e", "i")]
    row = tag | {
        "status": disposition,
        "start_us": lane.times[0] * 1e6,
        "target_us": lane.times[-1] * 1e6,
        "accepted": lane.it,
        "requested": (len(lane.times) - 1) * lane.req[-1],
        "wall_s": lane.receipt["elapsed_s"],
        "last_us": end,
        "last_saved_us": trace[-1]["time_s"] * 1e6,
        "last_frame": lane.req[2] + len(trace) - 1,
        "saved": len(trace),
        "clean_saves": int(lane.full.sum()),
        "first_inner_us": timing(lane, inner["first"]),
        "first_outer_us": timing(lane, other["low_step"]),
        "first_trace_us": timing(lane, other["strict_step"]),
        "first_active_us": timing(lane, other["hybrid_step"]),
        "accepted_full": int(full),
        "accepted_active": int(active),
        "physical_completion": int(full and code == 0),
        "active_completion": int(active and code == 0),
        "min_MW": np.min(mw) if len(trace) > 1 else None,
        "max_MW": np.max(mw) if len(trace) > 1 else None,
        "particle": max(np.max(abs(trace["particle_" + s])) for s in ("e", "i")),
        "energy": np.max(abs(trace["energy_error"])),
        "asymmetry": np.max(abs(trace["asymmetry"])),
        "compensated": np.max(abs(trace["energy_error"] - trace["asymmetry"])),
    }
    tables["runs"].append(row)
    for key, rows in [
        ("radial_stages", lane.radial),
        ("outer_stages", lane.outer),
        ("examples", lane.examples),
        ("intervention", [inner]),
        ("parent", [other]),
    ]:
        tables[key].extend(tag | v for v in rows)
    tables["modes"].extend(
        tag | {"time_us": timing(lane, r["step"])} | {k: r[k] for k in lane.modes.dtype.names}
        for r in lane.modes
    )
    note = "No extrapolation."
    if lane.stop:
        tables["stops"].append(tag | {"last_us": end} | lane.stop)
        note = f"Update refused at x{lane.stop['x']}, z{lane.stop['z']} ({lane.stop['cause']}). No extrapolation."
    return {
        "status": disposition,
        "last_us": end,
        "physical": bool(full and code == 0),
        "note": note,
    }


def reduce(root, prior, old, job, dest):
    inputs.guard(root, prior, old, job, dest, Path(__file__).parent)
    folder, packet, receipts = audit.archive(root, prior, job)
    base, _, _ = previous.checked(root, prior, old)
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
        )
    }
    series = {}
    controls = {}
    views = {}
    for sid in MODES:
        inputs.guard(root, folder)
        g, snaps = cases.load(root, sid, 24)
        _, (_, times, _), state, geometry = verify(root, sid)
        archive = {i: (times[i], state(i)[:9]) for i in range(2, run.LAST + 1)}
        ref_rms = {
            i: dynamics.spectrum(
                snaps[i][1][0, ..., 0] if i <= 1 else archive[i][1][0] / SCALES[0]
            )[2]["rms"]
            for i in range(run.LAST + 1)
        }
        for req, r in receipts.items():
            if req[0] != sid:
                continue
            inputs.guard(folder, dest)
            lane = audit.lane(req, r, folder, packet, g)
            info = account(lane, tables)
            if lane.stop:
                tables["feasibility"].extend(
                    dynamics.label(req) | v
                    for v in feasibility.measure(lane, chart.nodal(g)[..., 0])
                )
            series[req], windows = snapshots(lane, snaps, archive, geometry, tables)
            views[run.name(req)] = info | {"windows": windows}
            if req[1] == "cold":
                tables["onset"].append(
                    dynamics.onset(req, {i: v["rms"] for i, v in series[req].items()}, ref_rms)
                )
            if req[3] == "G":
                controls[req[:3]] = dynamics.control(lane, prior, base)
                tables["controls"].extend(controls[req[:3]])
    for req, measurements in series.items():
        if req[1] == "radial" and req[3] == "V":
            key = req[:3]
            tables["growth"].extend(
                dynamics.compare(req, series[(*key, "G", 1000)], measurements, controls[key])
            )
    tables["paired"] = dynamics.summary(tables["runs"], tables["growth"], tables["onset"])
    require(
        len(tables["runs"]) == 12 and len(tables["paired"]) == 4 and len(tables["controls"]) == 21,
        "incomplete panel",
    )
    response.output(dest, {k: rows for k, rows in tables.items() if rows})
    # Private paired measurements belong in the local viewer only.
    with (dest / "lanes.json").open("x") as out:
        json.dump(views, out, allow_nan=False, sort_keys=True, separators=(",", ":"))


if __name__ == "__main__":
    import sys

    reduce(*map(Path, sys.argv[1:]))
