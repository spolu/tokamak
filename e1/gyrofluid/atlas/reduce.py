"""End-to-end matched pilot. Only a kinetic clock paired to a saved state can enter a plot."""

from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.atlas import audit, overlay, profiles, run
from gyrofluid.ladder.cases import verify
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import ratio, require


def compare(w):
    rows = []
    for m, ref, model in zip(profiles.METRICS, w["ref"], w["model"], strict=True):
        require(len(ref) == len(model) == 34, "profile length")
        supported = sum(a is not None and b is not None for a, b in zip(ref, model, strict=True))
        err = None
        if supported == 34:
            err = ratio(
                sum(abs(a - b) for a, b in zip(ref, model, strict=True)), sum(map(abs, ref))
            )
        v, u = ref[11], model[11]  # 34 radii start at x1, so index 11 is cell 12.
        rows.append(
            {
                "metric": m["key"],
                "support": supported,
                "relative_l1": err,
                "ref_x12": v,
                "model_x12": u,
                "ratio_x12": ratio(u, v) if v is not None and u is not None else None,
            }
        )
    return rows


def qualify(arm, terminal):
    """Only cold, unflagged terminal 100-frame windows enter the expansion gate."""
    if arm != "cold" or terminal is None or not terminal["physical"]:
        return False
    require(terminal["kind"] == "mean" and terminal["label"] == "Terminal mean", "wrong gate")
    a = compare(terminal)
    if any(v["support"] != 34 for v in a):
        return False
    return (
        a[3]["ref_x12"] > 0
        and 0.5 <= a[3]["ratio_x12"] <= 2
        and all(r["ref_x12"] * r["model_x12"] > 0 for r in a[4:])
    )


def matched(root, prior, req, trace, cuts, full, archive):
    sid, _, first, last = req
    _, snaps = cases.load(root, sid, 24)
    _, (_, t, rev), state, geo = verify(root, sid)
    initial = overlay.restart(prior / "fetched/out", req, snaps, geo)
    require(
        initial["physical"] == full[0] and initial["last_us"] == trace[0]["time_s"] * 1.0e6,
        "replay",
    )
    yield first, first, "replay", initial
    for a, b, label in overlay.spans(first, last, first + len(trace) - 1):
        inputs.guard(root, prior)
        sl = slice(a - first, b - first + 1)
        times = t[a : b + 1]
        np.testing.assert_array_equal(trace["time_s"][sl], times)
        reference = np.stack([state(i)[:9] for i in range(a, b + 1)])
        w = overlay.window(label, times, reference, overlay.plane(cuts[sl]), geo, full[b - first])
        changes = list(dict.fromkeys(rev[a : b + 1]))
        if len(changes) > 1:
            w["label"] += " · revision change"
        if b == last and w["kind"] == "mean":
            require(
                round(w["first_us"], 2) == archive["first_us"]
                and round(w["last_us"], 2) == archive["last_us"],
                "archive window",
            )
            np.testing.assert_allclose(w["ref"], archive["profile"], atol=1.0e-12, rtol=1.0e-12)
        yield a, b, "/".join(changes), w


def timing(t, action, key):
    step = action[key + "_step"]
    return audit.seconds(t, step) * 1.0e6 if step is not None else None


def reduce(root, prior, job, dest, template):
    inputs.guard(root, prior, job, dest, template)
    folder, packet, results = audit.checked(root, prior, job)
    atlas = {c["id"]: c for c in profiles.archive(root)}
    lanes = {}
    tables = {k: [] for k in ("runs", "trace", "profiles", "activity", "stages", "stops")}
    for req, r in results.items():
        sid, arm, first, last = req
        key = {"run": sid, "arm": arm}
        trace, cuts, full, active, elapsed, stop, action, records, _ = audit.lane(
            root, prior, folder, req, r, packet
        )
        t = run.clocks(req, packet[str(run.paths(req)[2])])
        disposition = {0: "complete", 3: "stopped", 4: "timeout"}[r["exit"]]
        steps = action["cells"] // (6 * 36 * 16 * 24)
        require(elapsed == audit.seconds(t, steps), "accepted stage count")
        physical = bool(full[-1] and not action["corner"])
        active_ok = bool(active[-1] and not action["active"])
        terminal = None
        windows = []
        for a, b, source, w in matched(root, prior, req, trace, cuts, full, atlas[sid]):
            windows.append(w)
            if w["label"] == "Terminal mean":
                terminal = w
            meta = key | {
                "first": a,
                "last": b,
                "source": source,
                "kind": w["kind"],
                "first_us": w["first_us"],
                "last_us": w["last_us"],
                "physical": int(w["physical"]),
                "ref_bad": sum(w["bad_ref"]),
                "model_bad": sum(w["bad_model"]),
            }
            tables["profiles"].extend(meta | row for row in compare(w))
        require((terminal is not None) == (disposition == "complete"), "terminal substitution")
        note = "First pair: kinetic replay. Later pairs: archive clocks."
        if stop:
            tables["stops"].append(key | {"last_us": elapsed * 1e6} | stop)
            species = "electron" if stop["species"] == "elc" else "ion"
            note = (
                f"The solver stopped when {species} parallel temperature became nonpositive"
                f" in radial cell {stop['x']}, outside the plotted interior."
                if stop["x"] in (0, 35) and stop["Tpar"] <= 0
                else f"Rejected {species} update at x{stop['x']}, z{stop['z']}."
            )
        lanes[sid, arm] = {
            "status": disposition,
            "last_us": elapsed * 1.0e6,
            "physical": bool(physical and stop is None),
            "note": note,
            "windows": windows,
        }
        for v, ok, live in zip(trace, full, active, strict=True):
            tables["trace"].append(
                key
                | {
                    "frame": first + int(v["step"]) // run.SUB,
                    "physical": int(ok),
                    "active_pass": int(live),
                }
                | {k: v[k] for k in trace.dtype.names}
            )
        tables["activity"].append(key | action)
        tables["stages"].extend(key | row for row in records)
        mw = [np.diff(trace["heat_" + s]) / np.diff(trace["time_s"]) / 1.0e6 for s in ("e", "i")]
        tables["runs"].append(
            key
            | {
                "status": disposition,
                "start_us": 1e6 * t[0],
                "last_us": elapsed * 1.0e6,
                "target_us": t[-1] * 1.0e6,
                "requested_steps": (last - first) * run.SUB,
                "accepted_steps": steps,
                "wall_s": r["elapsed_s"],
                "last_frame": first + len(trace) - 1,
                "last_saved_us": trace[-1]["time_s"] * 1.0e6,
                "prior_physical": int(full[0]),
                "accepted_full_screen": int(physical),
                "accepted_active_screen": int(active_ok),
                "physical_completion": int(physical and terminal is not None),
                "first_new_trace_us": timing(t, action, "strict"),
                "first_new_active_us": timing(t, action, "hybrid"),
                "available_terminal": int(terminal is not None),
                "complete_averages": sum(w["kind"] == "mean" for w in windows),
                "min_mw": np.min(mw) if len(trace) > 1 else None,
                "max_mw": np.max(mw) if len(trace) > 1 else None,
                "max_particle_error": max(abs(trace["particle_" + s]).max() for s in ("e", "i")),
                "max_energy_error": abs(trace["energy_error"]).max(),
                "compensated": abs(trace["energy_error"] - trace["asymmetry"]).max(),
                "expansion_pass": int(qualify(arm, terminal)) if arm == "cold" else None,
            }
        )
    text = overlay.html(root, lanes, template)
    # The per-site measurements and populated viewer stay in the private output tree.
    tables["errors"] = [
        {k: v for k, v in row.items() if not k.endswith("_x12")} for row in tables["profiles"]
    ]
    response.output(dest, {k: rows for k, rows in tables.items() if rows})
    with (dest / "index.html").open("x") as f:
        f.write(text)


if __name__ == "__main__":
    import sys

    reduce(*map(Path, sys.argv[1:]))
