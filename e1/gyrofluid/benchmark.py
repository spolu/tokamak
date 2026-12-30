"""Score the frozen four-moment benchmark. Never imported by the solver."""

import argparse
import csv
import hashlib
import json
import re
import tarfile
from pathlib import Path

import numpy as np
from e0 import floor, moment9

from forecast import data, exports
from freerun import radial, startup_metrics

from . import inputs, start

PANEL = start.PILOT + start.VALID
END = dict(zip(PANEL, (659, 534, 999, 972, 607, 558), strict=True))
KEYS = ("ne", "Te", "Ti", "exb_turb", "Qe", "Qi")
CELLS = startup_metrics.INTERIOR
FROZEN = "79eb339607dd100498888cabdf91db63645b0776"
SHARED = "32ee0c101d4a555a77e4980762a7298dcb8eb6a5"
ORBIT = "b13171a91756e48a38c15679f14bcd234377f383"
METHODS = {FROZEN: "face", SHARED: "share", ORBIT: "orbit"}


def plane(raw, geo):
    """Invert snapshot() layout and apply exactly the E0 drift stencil on its support."""
    if raw.ndim != 2 or raw.shape[1] != 11 * 36 * 24 or not np.isfinite(raw).all():
        raise ValueError("Bad four-moment samples")
    split = 8 * 36 * 24
    q = raw[:, :split].reshape(-1, 2, 36, 24, 4).transpose(1, 4, 0, 2, 3).astype(float)
    phi = raw[:, split:].reshape(-1, 36, 24, 3).astype(float)
    fields = start.denormalize(q, phi[..., 1]).swapaxes(0, 1)[:, :, 1:-1]
    if np.any(moment9.nonpositive(fields)):
        raise ValueError("Invalid archived midplane")
    # The ExB drift is linear in phi. Only y and z neighbors enter its x component.
    b = geo["bmag"][1:-1, :, 7:10].astype(float)
    j = geo["jacobgeo"][1:-1, :, 8].astype(float)
    by, bz = geo["b_i"][1:, 1:-1, :, 8].astype(float)
    w = j.copy()
    w[:, [0, -1]] *= 0.5

    def cross(f):
        dy = np.gradient(f[..., 1], geo["y"][1] - geo["y"][0], axis=-1)
        dz = (f[..., 2] - f[..., 0]) / (geo["z"][9] - geo["z"][7])
        return by * dz - bz * dy

    vx = cross(phi[:, 1:-1] * start.T0) / (j * b[..., 1])
    drift = cross(b) / (j * b[..., 1] ** 2)
    return radial.Plane(fields, vx, drift, w / w.sum(axis=1, keepdims=True))


def native(root, sid):
    if sid not in PANEL:
        raise ValueError("Not a benchmark case")
    pilot = sid in start.PILOT
    (case,) = [c for c in exports.cohort("pilot" if pilot else "validation") if c.sid == sid]
    base = root / ("inputs" if pilot else "eddies/inputs")
    ref = root / "h1/receipts" / case.prefix / exports.MARKER
    path = base / case.prefix
    inputs.guard(path / "core", path / "extended", ref)
    run = data.load(base, case)
    if run.marker_sha256 != exports.digest(ref) or case.power != 1:
        raise ValueError("Reference changed")
    np.testing.assert_array_equal(run.frame, np.arange(END[sid] + 1))
    geo = inputs.geometry(path)
    with np.load(path / "core/geometry.npz", allow_pickle=False) as g:
        packet = start.pack(start.chart(g), start.normalize(run.fields[0]))
    # Use the original full 3D scoring path, independent of the fluid sample reader.
    cut = radial.midplane(run.fields, geo, CELLS)
    ny = np.sqrt(run.fields[:, 0].var(axis=2, dtype=float).mean(axis=(1, 2))) / start.N0
    return geo, hashlib.sha256(packet).hexdigest(), cut, ny, run.time_s * 1e6, run.revision


def fluid(folder, sid, geo, initial, *, frames=1000, substeps=250, cap=0.5):
    inputs.guard(folder)
    receipt = json.loads((folder / "receipt.json").read_bytes())
    if (
        receipt["case"],
        receipt["frames"],
        receipt["substeps"],
        receipt["cap_m"],
        receipt["power_MW"],
        receipt["input"],
    ) != (sid, frames, substeps, cap, 1.0, initial):
        raise ValueError("Wrong cold trajectory")
    if receipt["exit"] not in (0, 3):
        raise ValueError("Incomplete process record")
    ok = receipt["exit"] == 0
    files = {"trace.csv", "run.log", "plane.f32", "last.bin" if ok else "failure.bin"}
    if set(receipt["outputs"]) != files or any(
        exports.digest(folder / k) != receipt["outputs"][k] for k in files
    ):
        raise ValueError("Broken trajectory receipt")
    trace = np.genfromtxt(folder / "trace.csv", delimiter=",", names=True, ndmin=1)
    n = len(trace)
    if not 1 <= n <= frames + 1 or (n == frames + 1) != ok:
        raise ValueError("Incomplete frame count")
    np.testing.assert_array_equal(trace["frame"], np.arange(n))
    np.testing.assert_array_equal(trace["t_us"], np.arange(n) * 2)
    if (
        not np.isfinite(trace.view("f8")).all()
        or min(trace["min_n"].min(), trace["min_T"].min()) <= 0
    ):
        raise ValueError("Invalid accepted frame")
    raw = np.fromfile(folder / "plane.f32", dtype="<f4").reshape(n, -1)
    sample = plane(raw, geo)
    log = (folder / "run.log").read_text()
    failure = ""
    if ok:
        if f"completed {frames} max_energy_error" not in log:
            raise ValueError("Missing terminal line")
        # Last 3D state should agree with both the wire layout and the float64 trace.
        last = np.fromfile(folder / "last.bin", dtype="<f8")
        q = last[: 8 * 36 * 16 * 24].reshape(2, 36, 16, 24, 4)
        phi = last[8 * 36 * 16 * 24 :].reshape(36, 16, 24)
        np.testing.assert_array_equal(q[:, :, 8].astype("<f4").ravel(), raw[-1, : 8 * 36 * 24])
        np.testing.assert_array_equal(
            phi[:, 7:10].transpose(0, 2, 1).astype("<f4").ravel(), raw[-1, 8 * 36 * 24 :]
        )
        state = start.denormalize(q.transpose(0, 4, 1, 3, 2), phi.transpose(0, 2, 1))
        if not np.isfinite(state).all() or moment9.nonpositive(state[None]).any():
            raise ValueError("Bad terminal state")
        np.testing.assert_allclose(
            np.sqrt(q[0, ..., 0].var(axis=-1).mean()), trace["ny_rms"][-1], rtol=1e-10, atol=1e-15
        )
    else:
        match = re.search(r"^STOP step=(\d+) .*", log, re.MULTILINE)
        if not match or not (n - 1) * substeps <= int(match[1]) <= n * substeps:
            raise ValueError("Unexplained stop")
        failure = match[0]
    return sample, trace, receipt, failure


def instantaneous(p):
    """Remove each frame's ring mean, not the combined time and binormal mean."""
    w = p.weight
    n = p.fields[:, 0]

    def delta(x):
        a = x - x[..., 0:1]
        return a - (a * w).sum(axis=-1, keepdims=True)

    return ((delta(n) * delta(p.exb) * w).sum(axis=-1), (delta(n) ** 2 * w).sum(axis=-1))


def stats(p):
    """E0 estimates and delete-one-block errors, including the laminar limit."""
    if len(p.fields) != 100 or np.any(p.fields[:, :2] <= 0):
        raise ValueError("Expected a complete positive 100-frame density window")
    try:
        est, se, flags, _ = radial.window(p)
    except ValueError as exc:
        if str(exc) != "Undefined skewness at a radius":
            raise
        # No skewness or normalized velocity correlation is needed for these six metrics.
        d = moment9.diagnostics(p.fields, p.exb, p.grad_b)
        flags = radial.sampling(d, p.exb, p.weight)
        est = dict(zip(startup_metrics.METRICS, startup_metrics.history_stats(p), strict=True))
        parts = []
        for b in range(5):
            rows = np.arange(100) // 20 != b
            parts.append(
                startup_metrics.history_stats(
                    radial.Plane(p.fields[rows], p.exb[rows], p.grad_b, p.weight)
                )
            )
        se = dict(zip(startup_metrics.METRICS, 2 * np.std(parts, axis=0), strict=True))
    for key in KEYS:
        if not (np.isfinite(est[key]).all() and np.isfinite(se[key]).all()):
            raise ValueError("Nonfinite profile")
    return est, se, flags


def window(p, end):
    if end < 99 or end >= len(p.fields):
        raise ValueError("No such complete window")
    sl = slice(end - 99, end + 1)
    part = radial.Plane(p.fields[sl], p.exb[sl], p.grad_b, p.weight)
    est, se, flags = stats(part)
    yy, variance = instantaneous(part)
    d = moment9.diagnostics(part.fields, part.exb, part.grad_b)
    extras = {k: floor.average(d[k], p.weight) for k in ("Tpare", "Tperpe", "Tpari", "Tperpi")}
    extras.update(gamma_y=yy.mean(axis=0), ne_y_rms=np.sqrt(variance.mean(axis=0)))
    return est, se, flags, extras


def crosscheck(sid, values):
    """Compare against the pre-existing independent E3 freeze, including both heat signs."""
    path = exports.SPLIT.parent / "results/E3/fig11.csv"
    inputs.guard(path)
    seen = set()
    with path.open() as f:
        for r in csv.DictReader(f):
            k = r["metric"]
            if r["run"] == sid and r["window"] == "B" and k in KEYS:
                x = int(r["cell"])
                np.testing.assert_allclose(
                    values[k][x - 1], float(r["value"]), rtol=2e-8, atol=1e-8
                )
                seen.add((x, k))
    if seen != {(x, k) for k in KEYS for x in CELLS}:
        raise ValueError("Missing E3 profile")


def compare(sid, native_data, solution, tables):
    _, _, truth, refny, us, rev = native_data
    pred, t, receipt, failure = solution
    np.testing.assert_allclose(pred.fields[0, :8], truth.fields[0, :8], rtol=6e-7, atol=1e-12)
    np.testing.assert_allclose(pred.fields[0, 8], truth.fields[0, 8], rtol=0, atol=1e-6)
    last = len(t) - 1
    defects = [np.max(np.abs(t[k])) for k in ("n_e_error", "n_i_error", "energy_error")]
    tables["runs"].append(
        {
            "run": sid,
            "split": "pilot" if sid in start.PILOT else "validation",
            "frames": last,
            "native_us": us[-1],
            "native_end": len(us) - 1,
            "elapsed_s": receipt["elapsed_s"],
            "worst_ne": defects[0],
            "worst_ni": defects[1],
            "worst_energy": defects[2],
            "budget_flag": int(max(defects) > 1e-4),
            "min_n": t["min_n"].min() * start.N0,
            "min_T_eV": t["min_T"].min() * start.T0,
            "max_T_eV": t["max_T"].max() * start.T0,
            "max_abs_phi_V": t["max_phi"].max() * start.T0,
            "failure": failure,
        }
    )
    for label, p, ny, clock in (
        ("Gkeyll", truth, refny, us),
        ("fluid", pred, t["ny_rms"], t["t_us"]),
    ):
        yflux, var = instantaneous(p)
        for i in range(len(ny)):
            tables["onset"].append(
                {
                    "run": sid,
                    "model": label,
                    "frame": i,
                    "us": clock[i],
                    "revision": rev[i] if label == "Gkeyll" else "",
                    "ny_over_n0": ny[i],
                    "sep_ne": p.fields[i, 0, 11] @ p.weight[11],
                    "sep_y_rms": np.sqrt(var[i, 11]),
                    "sep_gamma_y": yflux[i, 11],
                }
            )
    for name, end in (("common", 499), ("native", len(us) - 1), ("fixed", 1000)):
        a = window(truth, end) if end < len(us) else None
        b = window(pred, end) if end <= last else None
        if sid in start.VALID and name == "native":
            crosscheck(sid, a[0])
        info = {"run": sid, "window": name, "first": end - 99, "last": end}
        for k in KEYS:
            err = None
            if a and b:
                denom = np.sum(np.abs(a[0][k]))
                if denom > 0:
                    err = np.sum(np.abs(b[0][k] - a[0][k])) / denom
            tables["errors"].append(
                {
                    **info,
                    "metric": k,
                    "native_support": int(a is not None),
                    "fluid_support": int(b is not None),
                    "relative_l1": err,
                    "sep_Gkeyll": a[0][k][11] if a else None,
                    "sep_fluid": b[0][k][11] if b else None,
                }
            )
        for source, result in (("Gkeyll", a), ("fluid", b)):
            if not result:
                continue
            est, se, flags, extra = result
            for i, cell in enumerate(CELLS):
                row = {
                    **info,
                    "model": source,
                    "cell": cell,
                    "r_cm": round((cell + 0.5) / 3 - 4, 6),
                }
                for key in KEYS:
                    row[key] = est[key][i]
                    row[key + "_se"] = se[key][i]
                    row[key + "_short"], row[key + "_drift"] = map(int, flags[key][i])
                row.update({k: v[i] for k, v in extra.items()})
                tables["profiles"].append(row)


def work_budget(t):
    out = {}
    for tag in ("e", "i"):
        signed = t["exchange_" + tag]
        total = t["absolute_" + tag]
        if abs(signed[0]) + abs(total[0]) != 0 or np.any(
            np.abs(np.diff(signed)) > np.diff(total) + 2e-13
        ):
            raise ValueError("Invalid work budget")
        out["exchange_" + tag] = signed[-1]
        out["absolute_" + tag] = total[-1]
    return out


def refinement(sid, primary, fine):
    a, b = primary[0].fields, fine[0].fields
    n = min(len(a), len(b))
    np.testing.assert_array_equal(a[0], b[0])
    rows = []
    for last in sorted({i for i in (22, 62, 80, 125, n - 1) if 0 < i < n}):
        part = slice(0, last + 1)
        estimates = []
        for p in (primary[0], fine[0]):
            d = moment9.diagnostics(p.fields[part], p.exb[part], p.grad_b)
            estimates.append(d)
        for key in ("ne", "ni", "Te", "Ti", "ue", "ui", "phi"):
            x, y = (v[key] for v in estimates)
            norm = np.linalg.norm(y.ravel())
            diff = np.linalg.norm((x - y).ravel())
            rows.append(
                {
                    "run": sid,
                    "end_us": last * 2,
                    "field": key,
                    "relative": diff / norm if norm else None,
                    "rms_difference": np.sqrt(np.mean((x - y) ** 2)),
                }
            )
    return rows


def run(root, job, out):
    inputs.guard(root, job, out, Path(__file__).parent)
    plan = json.loads((job / "plan.json").read_bytes())
    verified = json.loads((job / "verified.json").read_bytes())
    if (
        plan["revision"] not in METHODS
        or verified["plan"] != exports.digest(job / "plan.json")
        or verified["sha256"] != exports.digest(job / "result.tgz")
    ):
        raise ValueError("Wrong baseline record")
    cases = job / "fetched/out"
    method = METHODS[plan["revision"]]
    sharing = method != "face"
    expected = {sid + "-250-0.5" for sid in PANEL}
    if sharing:
        expected.update(sid + "-500-0.5" for sid in start.PILOT)
    if {p.name for p in cases.iterdir()} != expected:
        raise ValueError("Incomplete or unexpected panel")
    # Bind each receipt to the off-host archive, not just the extracted copies.
    with tarfile.open(job / "result.tgz", "r:gz") as tar:
        for name in sorted(expected):
            key = "out/" + name + "/receipt.json"
            if tar.extractfile(key).read() != (job / "fetched" / key).read_bytes():
                raise ValueError("Changed extracted receipt")
    tables = {k: [] for k in ("runs", "errors", "profiles", "onset")}
    if sharing:
        tables.update(refinement=[], fine=[])
    binaries = set()
    failed = False
    for sid in PANEL:
        inputs.guard(job, root, out)
        ref = native(root, sid)
        if plan["files"][f"input/{sid}.bin"] != ref[1]:
            raise ValueError("Input mismatch")
        result = fluid(cases / (sid + "-250-0.5"), sid, *ref[:2])
        binaries.add(result[2]["binary"])
        if result[2].get("work", "face") != method:
            raise ValueError("Unexpected work method")
        failed |= bool(result[3])
        compare(sid, ref, result, tables)
        if sharing:
            tables["runs"][-1].update(work_budget(result[1]))
            if sid in start.PILOT:
                fine = fluid(cases / (sid + "-500-0.5"), sid, *ref[:2], frames=125, substeps=500)
                if fine[2]["work"] != method:
                    raise ValueError("Refinement method mismatch")
                binaries.add(fine[2]["binary"])
                failed |= bool(fine[3])
                tables["refinement"].extend(refinement(sid, result, fine))
                tables["fine"].append(
                    {
                        "run": sid,
                        "frames": len(fine[1]) - 1,
                        "failure": fine[3],
                        "elapsed_s": fine[2]["elapsed_s"],
                        "worst_energy": np.max(np.abs(fine[1]["energy_error"])),
                        **work_budget(fine[1]),
                    }
                )
    if len(binaries) != 1 or int(failed) != verified["exit"]:
        raise ValueError("Inconsistent panel exit")
    inputs.guard(out)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        if not rows:
            continue
        with (out / (name + ".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "job", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.root, args.job, args.out)
