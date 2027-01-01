"""Secondary checks on the already frozen trajectories, including the declined proposals."""

import io
import subprocess
from collections import Counter

import numpy as np

from gyrofluid import inputs
from gyrofluid.inner import audit, dynamics, effect, static
from gyrofluid.ladder.cases import MODES
from gyrofluid.positive.oracle import positive, primitive
from gyrofluid.spatial.score import modal, mode, ratio, require


def phase(lane, control, refs, snaps):
    sid, arm, start, _, _ = lane.req
    require(arm == "radial" and control.req[:3] == lane.req[:3], "perturbation control")
    k = MODES[sid]
    result = []
    first = control.inner["first"]
    for i, (a, b) in enumerate(zip(lane.density, control.density, strict=False)):
        tag = start + i
        before = first is None or control.trace["step"][i] <= first
        require(control.times[i] == lane.times[i] and before, "off-clock or repaired comparator")
        x = snaps[tag][1][0, ..., 0] if i <= 1 else refs[tag][1][0] / 2e19
        _, s = dynamics.overlap(a, x)
        peak = s[k - 1]
        if i == 0:
            initial = peak
        mutual = modal(mode(a, k), mode(b, k))
        seed = modal(mode(lane.density[0], k), mode(x, k))
        result.append(
            dynamics.label(lane.req)
            | {
                "frame": tag,
                "time_us": lane.times[i] * 1e6,
                "k": k,
                "physical": int(lane.full[i]),
                "old_physical": int(control.full[i]),
                "inner": int(lane.trace["touched"][i] > 0),
                "gain": ratio(peak["amp"], initial["amp"]),
                "kinetic_gain": ratio(peak["ref"], initial["ref"]),
                "share": peak["share"],
                "ref_share": peak["ref_share"],
                "cosine": peak["signed"],
                "coherence": peak["coherence"],
                "deg": peak["angle_deg"],
                "vs_old": mutual["cosine"],
                "all_vs_old": effect.compare(a, b)[1],
                "seed_vs_ref": seed["cosine"],
                "all_vs_ref": effect.compare(a, x)[1],
                "all_seed_vs_ref": effect.compare(lane.density[0], x)[1],
            }
        )
    return result


def scan(exe, raw, j):
    inputs.guard(exe)
    cells = raw.reshape(-1, 2, 8, 4)
    rows = np.column_stack([np.full(len(cells), 2), j, cells.reshape(len(cells), 64)])
    stream = io.StringIO()
    np.savetxt(stream, rows, fmt="%.17g")
    words = subprocess.check_output([exe], input=stream.getvalue(), text=True).splitlines()
    require(len(words) == len(cells), "short replay")
    passed = []
    codes = []
    for row in words:
        head, *vals = row.split()
        require(head in ("reject", "ok"), "bad static disposition")
        if head == "reject":
            require(len(vals) == 3, "bad refusal")
            codes.append(vals[0])
            continue
        nums = np.asarray(vals, float)
        require(
            nums.shape == (73,) and np.isfinite(nums).all() and nums[6:9].max() < 1.0e-12,
            "static result",
        )
        codes.append("ok")
        passed.append(nums[9:].reshape(2, 8, 4))
    return codes, np.asarray(passed).reshape(-1, 2, 8, 4)


def failures(lane, jac, exe):
    path = lane.path / "failure.f64"
    inputs.guard(path, exe)
    raw = np.fromfile(path, "<f8").reshape(audit.SHAPE)
    st = lane.stop
    x, z, y = st["x"], st["z"], st["y"]
    v = raw[:, x, z, y]
    corners = static.E @ v
    arithmetic = v.mean(1)
    weighted = np.average(v, axis=1, weights=jac[x, z])
    edge = raw[:, 0].transpose(1, 2, 0, 3, 4)
    codes, passed = scan(exe, edge, jac[0].repeat(24, axis=0))
    counts = Counter(codes)
    rejected = sorted(set(codes) - {"ok"})
    where = [i for i, c in enumerate(codes) if c != "ok"]
    result = dynamics.label(lane.req) | {
        "species": st["species"],
        "x": x,
        "z": z,
        "y": y,
        "site_issue": st["cause"],
        "site_cpp": codes[24 * z + y] if x == 0 else None,
        "x0_cpp_ok": counts["ok"],
        "x0_cpp_failures": ";".join(f"{reason}:{counts[reason]}" for reason in rejected),
        "first_x0_cpp": where[0] if where else None,
        "independent_flags": int((~positive(static.E @ passed)).any(axis=(1, 2)).sum()),
        "all_bad_arithmetic_means": int((~positive(raw.mean(-2))).sum()),
        "all_bad_weighted_means": int(
            (~positive((raw * jac[None, :, :, None, :, None]).sum(-2))).sum()
        ),
    }
    for i, sp in enumerate(("e", "i")):
        result.update(
            {
                sp + "_bad_points": int((~positive(v[i])).sum()),
                sp + "_bad_vertices": int((~positive(corners[i])).sum()),
                sp + "_min_n": v[i, :, 0].min(),
                sp + "_min_vertex_n": corners[i, :, 0].min(),
                sp + "_mean_ok": int(positive(arithmetic[i])),
                sp + "_weighted_ok": int(positive(weighted[i])),
            }
        )
        for name, state in (("mean", arithmetic), ("weighted", weighted)):
            vals = primitive(state[i])
            result.update(
                {
                    sp + "_" + name + "_" + key: float(vals[t] * 100) if vals[0] > 0 else None
                    for t, key in [(2, "Tpar_eV"), (3, "Tperp_eV")]
                }
            )
    return result
