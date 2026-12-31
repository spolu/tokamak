"""Receipt-bound diagnostics for the two-resolution spatial DG panel. No model fitting."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.ladder import parallel
from gyrofluid.spatial import cases, panel, run

REV = "e9f46759cd1d9b18b9199d82e384ff76de8b8631"
PIN = "519237b42948f78f2b1d11ffd6a24b034fc7dd7c7412d6ba2f3ec53735ce96df"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def archive(job):
    plan, proof, folder = response.checked(job, {REV})
    files = plan["files"]
    code = "".join(files[k] for k in sorted(files) if not k.startswith("input/"))
    require(hashlib.sha256(code.encode()).hexdigest() == PIN, "deployment digest")
    ids = {k for k in files if k.startswith("input/")}
    jobs = run.roster(json.loads(jobs_bytes(job)))
    require(
        ids == {"input/jobs.json", *("input/" + run.stem(j) + ".bin" for j in jobs)}, "packet set"
    )
    require(
        {p.name for p in folder.iterdir()} == {run.name(j) for j in jobs}, "incomplete receipts"
    )
    require(
        proof["exit"] in (0, 1) and int((folder.parent / "status").read_text()) == proof["exit"],
        "wrong terminal status",
    )
    return files, proof["exit"], folder, jobs


def jobs_bytes(job):
    import tarfile

    with tarfile.open(job / "bundle.tgz", "r:gz") as f:
        plan = json.loads((job / "plan.json").read_bytes())
        members = f.getmembers()
        require(
            len(members) == len(plan["files"]) and {m.name for m in members} == set(plan["files"]),
            "changed roster",
        )
        for member in members:
            require(
                member.isfile()
                and hashlib.file_digest(f.extractfile(member), "sha256").hexdigest()
                == plan["files"][member.name],
                "bundle changed",
            )
        return f.extractfile("input/jobs.json").read()


def packet(folder, job, source):
    raw = json.loads((folder / "receipt.json").read_bytes())
    require(
        raw["request"] == job
        and raw["input"] == source
        and re.fullmatch("[a-f0-9]{64}", raw["binary"])
        and raw["elapsed_s"] > 0,
        "wrong request",
    )
    require(raw["exit"] in (0, 3), "unexpected solver exit")
    expected = {"trace.csv", "modes.csv", "origin.f64", "run.log"} | (
        {"final.f64", "potential.f64"} if raw["exit"] == 0 else {"failure.f64"}
    )
    require(
        set(raw["outputs"]) == expected
        and {v.name for v in folder.iterdir()} == expected | {"receipt.json"},
        "missing output",
    )
    for key, h in raw["outputs"].items():
        require(run.digest(folder / key) == h, "wrong output")
    return raw


def shape(ny):
    return (36, 16, ny, 8)


def phi(path, ny):
    a = np.fromfile(path, "<f8").reshape(shape(ny)).swapaxes(1, 2)
    require(np.isfinite(a).all(), "invalid potential")
    return a @ cases._basis().T / 8


def fields(path, ny, order, potential):
    a = np.fromfile(path, "<f8").reshape(2, *shape(ny), order).transpose(5, 0, 1, 3, 2, 4)
    require(np.isfinite(a).all(), "nonfinite state")
    n, m, H, P = a[:4]
    y = np.concatenate((n, m, 2 * (H - P), 2 * P)) @ cases._basis().T / 8
    return np.concatenate([y, potential[None]])


def mode(a, k):
    return np.fft.rfft(a - a[:, :1], axis=1, norm="forward")[:, k]


def norm(a):
    return float(np.sqrt(2 * np.mean(np.abs(a) ** 2)))


def ratio(a, b):
    return float(a / b) if b else None


def modal(model, target):
    return {
        "relative_l2": ratio(norm(model - target), norm(target)),
        "amplitude_ratio": ratio(norm(model), norm(target)),
        "cosine": ratio(
            np.vdot(model, target).real, np.linalg.norm(model) * np.linalg.norm(target)
        ),
    }


def targets(sid, ny, frame):
    if frame == 0:
        return (11 if sid == "00194" else 7,)
    if sid == "00194":
        return (11, 22) if ny == 48 else (11,)
    return (22,) if frame == 5 else (7,)


def band(sid, ny, truth):
    if ny == 24:
        return (74.0, 295.0) if sid == "00194" else (16.6, 66.0)
    return 0.5 * truth, 2 * truth


def failure(log, path, ny, width, steps):
    matches = re.findall(
        r"^STOP (\d+) (\d+) (\w+) (-?\d+) (\d+) (\S+) (\S+) (\S+) (\S+)$", log, re.MULTILINE
    )
    require(len(matches) == 1, "missing stage failure")
    it, stage, reason, s, node, *values = matches[0]
    it, stage, s, node = map(int, (it, stage, s, node))
    require(
        0 <= it <= steps and stage in range(4) and s in (0, 1) and reason in ("node", "mean"),
        "stop type",
    )
    bad = np.fromfile(path, "<f8").reshape(2, *shape(ny), width)
    x, z, y, b = map(int, np.unravel_index(node, shape(ny)))
    row = bad[s, x, z, y]
    q = row[b] if reason == "node" else row.mean(axis=0)
    n, m, H, P = q[:4]
    with np.errstate(all="ignore"):
        v = np.array([n, m / n, 2 * (H - P) / n - (m / n) ** 2, P / n])
    np.testing.assert_allclose(
        v, np.array(values, float), rtol=2.0e-10, atol=2.0e-13, equal_nan=True
    )
    require(
        not np.isfinite(q).all() or not np.isfinite(v).all() or min(v[[0, 2, 3]]) <= 0,
        "positive failed cell",
    )
    return {
        "step": it,
        "stage": stage,
        "reason": reason,
        "species": "ion" if s else "elc",
        "x": x,
        "y": y,
        "z": z,
        "node": b,
        "density": v[0],
        "u": v[1],
        "Tpar": v[2],
        "Tperp": v[3],
    }


def clocks(job, table, modes, end):
    _, ny, _, _, _, steps, dt = job
    times = table["step"]
    allowed = np.r_[0, 1, 5, np.arange(50, steps + 1, 50)]
    if end is None:
        require(len(times) == len(allowed), "missing endpoint")
    else:
        require(times[-1] <= end <= times[-1] + 50, "invalid prefix")
    np.testing.assert_array_equal(times, allowed[: len(times)])
    np.testing.assert_allclose(table["elapsed_us"], times * dt * 1.0e6 / steps, rtol=2.0e-15)
    ks = [7, 11] if ny == 24 else [7, 11, 22]
    np.testing.assert_array_equal(modes["step"], np.repeat(times, len(ks)))
    np.testing.assert_array_equal(modes["k"], np.tile(ks, len(times)))
    require(np.all((table["min_n"] > 0) & (table["min_T"] > 0)), "unphysical saved prefix")
    # Full discrepancy includes nonreciprocity. Only subtract it to isolate the integrator residual.
    np.testing.assert_allclose(
        table["work"] + table["field_work"],
        table["source_phi"] - table["lost_phi"],
        atol=2.0e-11,
        rtol=1.0e-9,
    )
    np.testing.assert_allclose(
        table["energy_error"],
        table["delta_total"]
        - table["injected"]
        + table["lost"]
        - table["source_phi"]
        + table["lost_phi"],
        atol=3.0e-13,
    )
    scale = table[0]["field"] + table[0]["kinetic"]
    np.testing.assert_allclose(
        (table["kinetic"] - table[0]["kinetic"]) / scale,
        table["work"] + table["injected"] - table["lost"],
        atol=5.0e-11,
        rtol=1.0e-9,
    )


def verify_sample(f, r, modes):
    bad = cases.check(f)
    require(
        not bad["mean"]
        and not bad["gauss"]
        and bad["corner"] == r["bad_corner"]
        and sum(bad["face_" + axis] for axis in "xyz") == r["bad_face"],
        "trace mismatch",
    )
    n, m, t, p = np.split(f[:8] @ cases._basis(), 4)
    np.testing.assert_allclose(
        [n.min(), min((t / n - (m / n) ** 2).min(), (p / (2 * n)).min())],
        [r["min_n"], r["min_T"]],
        atol=2.0e-12,
    )
    for row in modes[modes["step"] == r["step"]]:
        k = int(row["k"])
        values = [norm(mode(f[i, ..., j], k)) for i, j in [(0, 0), (0, 2), (8, 2)]]
        np.testing.assert_allclose(
            values, [row["ne"], row["ne_y"], row["phi_y"]], atol=4.0e-15, rtol=2.0e-9
        )


def samples(sid, ny, tag, arm, f, truth, k, final, passed):
    init = mode(f[0, ..., 0], k)
    end = mode(truth[0, ..., 0], k)
    if tag == 0:
        return None
    target = norm(end) / norm(init)
    lower, upper = band(sid, ny, target)
    pred = mode(final[0, ..., 0], k) if final is not None else None
    gain = norm(pred) / norm(init) if pred is not None else None
    return {
        "k": k,
        "initial": norm(init),
        "ref_gain": target,
        "gain": gain,
        "min_gain": lower,
        "max_gain": upper,
        "inside_band": int(lower <= gain <= upper) if gain is not None else None,
        "screened_hit": int(passed and gain is not None and lower <= gain <= upper),
        "error_log": abs(np.log(gain / target)) if gain else None,
        **(
            modal(pred, end)
            if pred is not None
            else dict.fromkeys(("relative_l2", "amplitude_ratio", "cosine"))
        ),
    }


def one(folder, job, source, g, initial, truth, bad, independent, out):
    sid, ny, tag, arm, width, steps, dt = job
    key = dict(zip(("run", "ny", "frame", "arm", "moments", "steps"), job[:6], strict=True))
    entered = not run.reject(sid, arm)
    done = passed = False
    final = None
    exe = None
    summary = dict.fromkeys(
        (
            "elapsed_s",
            "valid_prefix_us",
            "stop_step",
            "stop_stage",
            "first_trace",
            "gram_step",
            "gram_stage",
            "gram_hits",
            "particle_error",
            "energy_error",
            "asymmetry",
            "integrator_error",
            "min_n",
            "min_T",
            "max_bad_face",
            "max_bad_corner",
            "min_MW",
            "max_MW",
        )
    )
    if entered:
        info = packet(folder, job, source)
        exe = info["binary"]
        log = (folder / "run.log").read_text()
        trace = response.load(folder / "trace.csv")
        modes = response.load(folder / "modes.csv")
        done = info["exit"] == 0
        status = "complete" if done else "stop"
        end = None
        gram = [int(trace[-1][k]) for k in ("gram_step", "gram_stage", "gram_node", "gram_hits")]
        if done:
            require(
                log.endswith(f"complete {steps}\n") and "STOP" not in log, "bad terminal record"
            )
            final = fields(folder / "final.f64", ny, width, phi(folder / "potential.f64", ny))
            verify_sample(final, trace[-1], modes)
        else:
            fail = failure(log, folder / "failure.f64", ny, width, steps)
            end = fail["step"]
            summary.update(stop_step=end, stop_stage=fail["stage"])
            out["stops"].append(key | fail | {"before_us": end * dt * 1.0e6 / steps})
            (record,) = re.findall(r"^gram (-?\d+) (-?\d+) (-?\d+) (\d+)$", log, re.MULTILINE)
            gram = list(map(int, record))
        clocks(job, trace, modes, end)
        start_phi = phi(folder / "origin.f64", ny)
        np.testing.assert_allclose(start_phi[..., 0], independent, rtol=2.0e-9, atol=1.0e-10)
        state = initial.copy()
        state[8] = start_phi
        verify_sample(state, trace[0], modes)
        flags = trace["bad_face"] + trace["bad_corner"]
        invalid = bool(np.any(flags) or gram[-1] or np.any(trace["bad_gram"]))
        passed = done and not invalid
        heat = np.array([np.diff(trace[c]) for c in ("heat_e", "heat_i")]) / np.diff(
            trace["elapsed_us"]
        )
        summary.update(
            elapsed_s=info["elapsed_s"],
            valid_prefix_us=trace[-1]["elapsed_us"],
            first_trace=int(trace["step"][flags > 0][0]) if np.any(flags) else None,
            gram_step=gram[0] if gram[-1] else None,
            gram_stage=gram[1] if gram[-1] else None,
            gram_hits=gram[-1] if width == 6 else None,
            particle_error=max(np.max(abs(trace[t])) for t in ("particle_e", "particle_i")),
            energy_error=np.max(abs(trace["energy_error"])),
            asymmetry=np.max(abs(trace["asymmetry"])),
            integrator_error=np.max(abs(trace["energy_error"] - trace["asymmetry"])),
            min_n=trace["min_n"].min(),
            min_T=trace["min_T"].min(),
            max_bad_face=int(trace["bad_face"].max()),
            max_bad_corner=int(trace["bad_corner"].max()),
            min_MW=heat.min() if heat.size else None,
            max_MW=heat.max() if heat.size else None,
        )
        out["trace"].extend(key | {k: t[k] for k in trace.dtype.names} for t in trace)
        out["modes"].extend(key | {k: t[k] for k in modes.dtype.names} for t in modes)
        for k in targets(sid, ny, tag):
            if not tag:
                continue
            for at, y, ref in [("start", state, initial), ("end", final, truth)]:
                if y is None:
                    continue
                for label, i, j in [("ne", 0, 0), ("ne_y", 0, 2), ("phi_y", 8, 2)]:
                    pred, actual = mode(y[i, ..., j], k), mode(ref[i, ..., j], k)
                    out["phase"].append(
                        key
                        | {
                            "at": at,
                            "k": k,
                            "field": label,
                            "model": norm(pred),
                            "native": norm(actual),
                            **modal(pred, actual),
                        }
                    )
        if done:
            for i, label in [(0, "ne"), (1, "ni"), (8, "phi")]:
                a = final[i, ..., 0]
                b = truth[i, ..., 0]
                x = a - a.mean(axis=1, keepdims=True)
                y = b - b.mean(axis=1, keepdims=True)
                out["fields"].append(
                    key
                    | {
                        "field": label,
                        "rms": norm(x) / np.sqrt(2),
                        "ref_rms": norm(y) / np.sqrt(2),
                        **modal(x, y),
                    }
                )
    else:
        require(bad["gauss"] > 0 and not folder.exists(), "rejection")
        status = "rejected"
    out["runs"].append(
        key | {"status": status, "screen_pass": int(passed), "duration_us": dt * 1.0e6, **summary}
    )
    for k in targets(sid, ny, tag):
        row = samples(sid, ny, tag, arm, initial, truth, k, final, passed)
        if row:
            out["gains"].append(key | {"status": status, **row})
    return exe, entered and not done


def reduce(root, job, dest):
    inputs.guard(root, job, dest, Path(__file__).parent)
    files, code, folder, jobs = archive(job)
    out = {
        k: [] for k in ("admission", "runs", "trace", "modes", "stops", "gains", "phase", "fields")
    }
    binaries = {24: set(), 48: set()}
    failed = False
    todo = {run.name(j): j for j in jobs}
    for key, (g, a, b, x, y, bad) in panel.origins(root):
        inputs.guard(job, root, dest)
        sid, ny, tag, arm = key
        label = run.stem(key)
        entered = not run.reject(sid, arm)
        out["admission"].append(
            {
                "run": sid,
                "ny": ny,
                "frame": tag,
                "arm": arm,
                "us": a * 1.0e6,
                "end_us": b * 1.0e6,
                "admit": int(entered),
                **bad,
                **{"target_" + k: v for k, v in cases.check(y).items()},
            }
        )
        source = independent = None
        if entered:
            source = hashlib.sha256(cases.packet(g, x)).hexdigest()
            require(files["input/" + label + ".bin"] == source, "origin mismatch")
            independent = parallel.projected(g, x[1] - x[0], "all8")
        for width in (4, 6):
            for steps in run.steps(tag):
                req = [*key, width, steps, b - a]
                if entered:
                    require(todo.pop(run.name(req)) == req, "request drift")
                exe, stopped = one(
                    folder / run.name(req), req, source, g, x, y, bad, independent, out
                )
                if exe:
                    binaries[ny].add(exe)
                failed |= stopped
    require(
        not todo
        and all(len(b) == 1 for b in binaries.values())
        and len(out["runs"]) == 48
        and int(failed) == code,
        "terminal status",
    )
    response.output(dest, {k: v for k, v in out.items() if v})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "job", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    reduce(args.root, args.job, args.out)
