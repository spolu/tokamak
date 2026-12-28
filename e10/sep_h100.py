"""E10-SEP-C on eight H100s. Matched A and C, direct diffusion in every lane."""

import json
from pathlib import Path

import numpy as np
from forecast.exports import digest
from freerun import continuation, twins

from . import sep_phase as phase
from . import sep_turn as turn

LIBRARY = "168afd862c5dec26f5b8271a7f5e523fe3c76c93890878c55c1d4b4105708f87"
KEYS = ("nt-a0", "nt-c0", "pt-c0", "pt-a0", "nt-c1", "nt-a1", "pt-a1", "pt-c1")
SIDES = {"nt": phase.NT, "pt": phase.PT}
LEADS = 17


def need(test, message):
    if not test:
        raise ValueError(message)


def outputs():
    files = {"gate.json", "runtime.json", "report.json"}
    for key in KEYS:
        files.add(key + "/solver.log")
        files.update(f"{key}/{i:02}.{ext}" for i in range(LEADS) for ext in ("npz", "log"))
    return files


def driver(source, arm):
    """Apply identical instrumentation to the two already defined boundary prescriptions."""
    need(arm in ("a", "c"), "Unexpected connection")
    text = (twins.deck if arm == "a" else turn.deck)(source)
    insert = {
        "#include <rt_arg_parse.h>": "#include <rt_arg_parse.h>\n"
        + Path(__file__).with_suffix(".h").read_text(),
        "  if (times[0] != t_curr) return 35;": """  if (times[0] != t_curr || frame_curr != 505 ||
      app->num_species != 2 || app->poly_order != 1 || app->local.volume != 13824) return 35;
  miller_begin(11, app->species[0].lbo.coll_slvr, app->species[1].lbo.coll_slvr);
  long sep_flux = 0;""",
        "    const double end = times[lead];": """    const double end = times[lead];
    const long sep_before = bench_launch_mode(0);""",
        "    int id = frame_curr+lead;": r"""    sep_flux += bench_launch_mode(0) - sep_before;
    if (lead && (!sep_compare(&app->species[0]) || !sep_compare(&app->species[1]))) return 41;
    printf("\nSEP sample %d %ld %d\n", lead, sep_flux, lead ? 2 : 0);
    miller_report();
    int id = frame_curr+lead;""",
    }
    for old, new in insert.items():
        need(text.count(old) == 1, "Changed E3 driver")
        text = text.replace(old, new)
    return text


def placement(devices):
    need(len(devices) == len(set(devices)) == len(KEYS), "Eight distinct GPUs required")
    return dict(zip(KEYS, devices, strict=True))


def verify_placement(devices, proof):
    assigned = placement(devices)
    need(set(proof) == set(KEYS), "Incomplete placement")
    pids = [proof[k]["pid"] for k in KEYS]
    need(len(set(pids)) == 8 and all(isinstance(p, int) and p > 1 for p in pids), "Bad PID set")
    need(all(proof[k]["device"] == assigned[k] for k in KEYS), "Wrong GPU")


def references(folder, plan):
    need(plan["solver"] == twins.REVISION and tuple(plan["arms"]) == KEYS, "Wrong solver or panel")
    need(plan["library"] == LIBRARY and set(plan["data"]) == set(SIDES), "Wrong runtime")
    refs = {}
    for side, sid in SIDES.items():
        spec = plan["data"][side]
        path = folder / (side + ".npz")
        need(digest(path) == plan["references"][side] and spec["sid"] == sid, "Changed reference")
        with np.load(path, allow_pickle=False) as rec:
            ref = dict(rec)
        need(
            ref["origin"].shape == (9, 36, 24, 16, 8) and np.isfinite(ref["origin"]).all(), "Origin"
        )
        m = ref["matrices"]
        need(m.shape == (3, 12, 24, 4, 4) and np.isfinite(m).all(), "Face operator")
        np.testing.assert_array_equal(ref["times"], phase.clocks(sid, spec["row"]))
        need(set(spec["bases"]) == {"elc", "ion"}, "Missing distributions")
        for sp, entry in spec["bases"].items():
            need(entry["key"] == f"gkeyll_tcv_miller_scan_{sid}-{sp}_505.gkyl", "Restart name")
        refs[side] = ref
    return refs


def diagnostics(key, lead, dg, ref):
    need(key in KEYS and 0 <= lead < LEADS, "Bad observation")
    need(dg.shape == (9, 36, 24, 16, 8) and np.isfinite(dg).all(), "Invalid native output")
    face = turn.residuals(dg[8], ref["matrices"])
    idx = 0 if key[3] == "a" else 2
    need(face[idx] < min(1e-6, *np.delete(face, idx)), "Assigned trace mismatch")
    result = {"trace_abc": face.tolist()}
    if not lead:
        result["relative_origin_rms"] = continuation.check_initial(
            dg[..., 0] / np.sqrt(8), ref["origin"][..., 0] / np.sqrt(8)
        )
    return result


class Clock:
    """Parse the same live events and archived prefixes, including every adaptive retry count."""

    def __init__(self, times):
        self.times = times
        self.lead = self.steps = self.caps = 0
        self.now = times[0]
        self.sample = self.diffusion = None

    def event(self, line):
        if line.startswith("TWIN step "):
            need(1 <= self.lead < LEADS and self.sample is None, "Step outside interval")
            self.steps += 1
            self.now, cap = continuation.verify_step(
                line, self.steps, self.now, self.times[self.lead]
            )
            self.caps += int(cap)
        elif line.startswith("SEP sample "):
            need(
                self.lead < LEADS and self.sample is None and self.now == self.times[self.lead],
                "Bad sample clock",
            )
            self.sample = list(map(int, line.split()[2:]))
            need(
                len(self.sample) == 3
                and self.sample[0] == self.lead
                and self.sample[2] == (2 if self.lead else 0),
                "Diffusion replay",
            )
        elif line.startswith("PILOT diffusion "):
            need(self.sample is not None and self.diffusion is None, "Unexpected diffusion count")
            self.diffusion = list(map(int, line.split()[2:]))
        elif line.startswith("TWIN frame "):
            j = self.lead
            need(
                j < LEADS and self.sample is not None and self.now == self.times[j],
                "Missing sample",
            )
            st = continuation.verify_frame(line, phase.ORIGIN + j, self.now, self.steps)
            rhs = st["rhs"]
            need(self.diffusion == [11, rhs, rhs, rhs, rhs, 0, 0], "Not direct diffusion")
            need(self.sample[1] == 2 * rhs, "Flux dispatch")
            st.update(
                lead=j,
                frame=phase.ORIGIN + j,
                time_s=float(self.now),
                limited=self.caps,
                flux=self.sample[1],
                replays=self.sample[2],
                direct=2 * rhs,
            )
            self.sample = self.diffusion = None
            self.lead += 1
            return st
        elif line.startswith(("TWIN ", "SEP ", "PILOT ")):
            raise ValueError("Unexpected solver event")
        return None


def verify(base, refs):
    """Verify every observation, clock prefix and gate, independent of any guest process state."""
    runtime = json.loads((base / "runtime.json").read_bytes())
    gate = json.loads((base / "gate.json").read_bytes())
    report = json.loads((base / "report.json").read_bytes())
    need(
        runtime["library"] == LIBRARY and runtime["assignment"] == placement(runtime["devices"]),
        "Runtime",
    )
    verify_placement(runtime["devices"], gate["placement"])
    need(report["status"] == "complete" and report["job"] == "panel", "Panel incomplete")
    need(report["placement"] == gate["placement"] and set(gate["origins"]) == set(KEYS), "Gate")
    history = report["records"]
    need(set(history) == set(KEYS), "Missing arm")
    for key in KEYS:
        side = key[:2]
        ref = refs[side]
        d = base / key
        rows = history[key]
        need(len(rows) == LEADS and rows[0] == gate["origins"][key], "Missing observations")
        clock = Clock(ref["times"])
        prefix = b""
        wall = 0
        for j, r in enumerate(rows):
            chunk = (d / f"{j:02}.log").read_bytes()
            need(chunk.startswith(prefix) and chunk.endswith(b"\n"), "Clock prefix")
            lines = chunk[len(prefix) :].decode().splitlines()
            frames = [
                (i, st) for i, line in enumerate(lines) if (st := clock.event(line)) is not None
            ]
            need(
                len(frames) == 1 and frames[0][0] == len(lines) - 1 and clock.lead == j + 1,
                "Clock coverage",
            )
            need(
                all(r[k] == v for k, v in frames[0][1].items()) and wall < r["wall_s"],
                "Changed clock",
            )
            wall = r["wall_s"]
            with np.load(d / f"{j:02}.npz", allow_pickle=False) as rec:
                need(str(rec["sid"]) == SIDES[side] and str(rec["branch"]) == key, "Changed lane")
                need(json.loads(str(rec["info"])) == r, "Changed record")
                expected = diagnostics(key, j, rec["dg"], ref)
            for k, v in expected.items():
                np.testing.assert_allclose(
                    r[k], v, rtol=1e-9, atol=5e-14 if k == "trace_abc" else 1e-22
                )
            prefix = chunk
        log = (d / "solver.log").read_bytes()
        need(log.startswith(prefix) and clock.steps > 0, "Incomplete solver log")
        for line in log[len(prefix) :].decode().splitlines():
            clock.event(line)
    return gate["origins"], history
