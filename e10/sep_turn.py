"""E10-SEP-C: double the actual two callbacks. Only two new 32 µs trajectories."""

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from forecast.exports import digest
from freerun import twins
from freerun.continuation import check_initial, verify_frame, verify_step

from . import sep_phase as phase

JOBS = {"nt-turn": phase.NT, "pt-turn": phase.PT}


def deck(source):
    text = twins.deck(source)
    for side, s in (("lo", "-"), ("up", "")):
        shift = f"app->r0/app->q0*alpha(r, {s}app->Lz/2.0, 0.0, ctx)"
        stmt = "fout[0] = -" + shift + ";"
        if text.count(stmt) != 1 or text.count(".aux_profile = bc_shift_func_" + side) != 2:
            raise ValueError("Unexpected parallel boundary")
        text = text.replace(stmt, "fout[0] = 2.0*(-" + shift + ");")
    return text


def residuals(phi, matrices):
    """Independent face check on the guest before each solver acknowledgement.

    Matrices use six-point split quadrature in sep_turn_operator. Keep all
    four xy coefficients including the contributions of the four z slopes.
    """
    if phi.shape != (36, 24, 16, 8) or matrices.shape != (3, 12, 24, 4, 4):
        raise ValueError("Bad boundary support")

    def face(values, s):
        return (values[..., [0, 1, 2, 4]] + s * np.sqrt(3) * values[..., [3, 5, 6, 7]]) / np.sqrt(8)

    def norm(a):
        b = a.copy()
        b[..., :2] -= b[..., :2].mean(axis=-2, keepdims=True)
        return np.linalg.norm(b.reshape(-1, 12 * 24 * 4), axis=1)

    lower = face(phi[:12, :, 0], -1)
    upper = face(phi[:12, :, -1], 1)
    samples = upper[:, (np.arange(24)[:, None] + np.arange(24)) % 24, :]
    pred = np.einsum("axdji,xydi->axyj", matrices, samples)
    errors = norm(pred - lower) / norm(lower)
    if not np.isfinite(errors).all():
        raise ValueError("Undefined boundary")
    return errors


def require_turn(phi, matrices):
    a, b, c = residuals(phi, matrices)
    if not c < min(a, b, 1e-6):
        raise ValueError("Assigned full-turn trace failed")
    return [float(a), float(b), float(c)]


def run(binary: Path, folder: Path, job, row, copies, archive, std, matrices, guard, publish, log):
    """Same E3 bounded solver and exact clocks. Durable prefix and face gate before ACK."""
    if job not in JOBS or folder.name != "turn":
        raise ValueError("Unexpected experiment")
    sid = JOBS[job]
    times = phase.clocks(sid, row)
    if (
        set(copies) != {"elc", "ion"}
        or archive.shape != (17, 9, 36, 24, 16, 8)
        or not np.isfinite(archive).all()
    ):
        raise ValueError("Incomplete native evidence")

    def verify_inputs():
        for sp, entry in copies.items():
            name = f"gkeyll_tcv_miller_scan_{sid}-{sp}_{phase.ORIGIN}.gkyl"
            if (
                entry["key"] != name
                or (folder / name).is_symlink()
                or digest(folder / name) != entry["sha256"]
            ):
                raise ValueError("Changed native checkpoint")

    guard()
    verify_inputs()
    with (folder / "targets.txt").open("x") as out:
        out.writelines(f"{t:.17g}\n" for t in times)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    cmd = [str(binary.resolve()), "-g", "-r", str(phase.ORIGIN), "-o", phase.options(sid)]
    start = time.monotonic()
    records = []
    steps = caps = 0
    now = times[0]
    with (
        (folder / "solver.log").open("x") as stream,
        subprocess.Popen(
            cmd,
            cwd=folder,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.PIPE,
            text=True,
            bufsize=1,
        ) as proc,
    ):
        try:
            for line in proc.stdout:
                stream.write(line)
                lead = len(records)
                if line.startswith("TWIN step "):
                    if not 1 <= lead <= twins.LEADS:
                        raise ValueError("Step outside window")
                    steps += 1
                    now, limited = verify_step(line, steps, now, times[lead])
                    caps += int(limited)
                    if steps % 25 == 0:
                        stream.flush()
                        guard()
                    if steps == 1 or steps % 100 == 0:
                        log(
                            "turn",
                            "step",
                            steps,
                            "us",
                            round(1e6 * (now - times[0]), 4),
                            "elapsed",
                            round(time.monotonic() - start, 2),
                        )
                elif line.startswith("TWIN frame "):
                    guard()
                    stream.flush()
                    if lead > twins.LEADS or now != times[lead]:
                        raise ValueError("Unexpected frame")
                    frame = phase.ORIGIN + lead
                    st = verify_frame(line, frame, now, steps)
                    dg = twins.diagnostics(folder, sid, frame, now)
                    if dg.shape != (9, 36, 24, 16, 8) or not np.isfinite(dg).all():
                        raise ValueError("Invalid native output")
                    face = require_turn(dg[8], matrices)
                    mean = dg[..., 0] / np.sqrt(8)
                    truth = archive[lead, ..., 0] / np.sqrt(8)
                    st.update(
                        lead=lead,
                        frame=frame,
                        time_s=float(now),
                        limited=caps,
                        wall_s=time.monotonic() - start,
                        archive=twins.metrics(mean, truth, std),
                        trace_abc=face,
                    )
                    if lead == 0:
                        st["relative_origin_rms"] = check_initial(mean, truth)
                    path = folder / f"{lead:02}.npz"
                    with path.open("xb") as f:
                        np.savez(
                            f, dg=dg, info=json.dumps(st, allow_nan=False), sid=sid, branch="turn"
                        )
                    with np.load(path, allow_pickle=False) as rec:
                        np.testing.assert_array_equal(rec["dg"], dg)
                    publish(path)
                    records.append(st)
                    log(
                        "turn",
                        "verified",
                        lead,
                        "steps",
                        steps,
                        "trace",
                        f"{face[2]:.3g}",
                        "elapsed",
                        round(time.monotonic() - start, 2),
                    )
                    guard()
                    proc.stdin.write(f"{frame}\n")
                    proc.stdin.flush()
            if proc.wait(timeout=45) != 0 or len(records) != len(times) or not steps:
                raise RuntimeError("Incomplete Gkeyll continuation")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=30)
    verify_inputs()
    publish(folder / "solver.log")
    return records
