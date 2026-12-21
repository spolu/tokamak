"""Run a single bounded E3-2b branch. The solver waits for each frame's durable receipt."""

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from forecast.exports import digest

from . import twins


def verify_step(line, n, now, target):
    tag, what, step, clock, suggested, capped, actual = line.split()
    t, guess, proposal, dt = map(float, (clock, suggested, capped, actual))
    if (
        tag != "TWIN"
        or what != "step"
        or int(step) != n
        or not 1 <= n <= 80000
        or not 0 < dt <= proposal == min(guess, target - now)
        or t != now + dt
        or not now < t <= target
    ):
        raise ValueError("Changed adaptive step")
    return t, proposal < guess


def verify_frame(line, frame, target, n):
    tag, what, index, t, updates, rhs, f2, f3 = line.split()
    steps, calls, two, three = map(int, (updates, rhs, f2, f3))
    if (
        tag != "TWIN"
        or what != "frame"
        or int(index) != frame
        or float(t) != target
        or steps != n
        or not 0 <= three <= two
        or calls != 3 * steps + 2 * two + three
    ):
        raise ValueError("Frame or RK accounting mismatch")
    return {"steps": steps, "rhs": calls, "stage2": two, "stage3": three}


def check_initial(state, archived):
    """Reject wrong states. Keep genuinely different recomputed potentials visible."""
    axes = (1, 2, 3)
    ratio = np.sqrt(np.sum((state - archived) ** 2, axis=axes) / np.sum(archived**2, axis=axes))
    if not (np.all(ratio[:8] < 1e-5) and ratio[8] < 0.1):
        raise ValueError("Review initial moment or potential mismatch")
    return ratio.tolist()


def run(
    binary: Path,
    folder: Path,
    sid,
    row,
    branch,
    copies,
    archive,
    std,
    guard,
    publish,
    log,
    *,
    single_gpu=False,
):
    """One single-rank process on a dedicated GPU, no resume and no post-hoc retiming."""
    start = twins.STATES[sid][0]
    times = twins.clocks(sid, row)
    slot = list(twins.BRANCHES).index(branch)
    # A branch keeps its scientific label even on a host with only device 0.
    gpu = 0 if single_gpu else slot
    binary = binary.resolve()
    # Only the child changes cwd. Keep the caller's path convention so the
    # publisher can derive the same branch key from a relative or absolute root.

    def sources():
        for entry in copies.values():
            if digest(folder / entry["key"]) != entry["copies"][branch]["sha256"]:
                raise ValueError("Modified distribution")

    sources()
    with (folder / "targets.txt").open("x") as out:
        out.writelines(f"{t:.17g}\n" for t in times)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    args = [str(binary), "-g", "-r", str(start), "-o", twins.options(sid)]
    guard()
    wall = time.monotonic()
    records = []
    n = caps = 0
    now = times[0]
    with (
        (folder / "solver.log").open("x") as stream,
        subprocess.Popen(
            args,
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
                    n += 1
                    now, limited = verify_step(line, n, now, times[lead])
                    caps += int(limited)
                    if n % 25 == 0:
                        stream.flush()
                        guard()
                    if n == 1 or n % 250 == 0:
                        log(
                            branch,
                            "step",
                            n,
                            "us",
                            round(1e6 * (now - times[0]), 4),
                            "elapsed",
                            round(time.monotonic() - wall, 2),
                        )
                elif line.startswith("TWIN frame "):
                    guard()
                    if lead > twins.LEADS or now != times[lead]:
                        raise ValueError("Missing or extra output")
                    st = verify_frame(line, start + lead, now, n)
                    dg = twins.diagnostics(folder, sid, start + lead, now)
                    mean = dg[..., 0] / np.sqrt(8)
                    truth = archive[lead, ..., 0] / np.sqrt(8)
                    st.update(
                        lead=lead,
                        frame=start + lead,
                        time_s=float(now),
                        limited=caps,
                        wall_s=time.monotonic() - wall,
                        archive=twins.metrics(mean, truth, std),
                    )
                    if not lead:
                        st["relative_origin_rms"] = check_initial(mean, truth)
                    stream.flush()
                    path = folder / f"{lead:02}.npz"
                    with path.open("xb") as out:
                        np.savez(
                            out, dg=dg, info=json.dumps(st, allow_nan=False), sid=sid, branch=branch
                        )
                    with np.load(path, allow_pickle=False) as got:
                        np.testing.assert_array_equal(got["dg"], dg)
                    publish(path)
                    records.append(st)
                    log(
                        branch,
                        "verified",
                        lead,
                        "steps",
                        n,
                        "elapsed",
                        round(time.monotonic() - wall, 2),
                    )
                    guard()
                    proc.stdin.write(f"{start + lead}\n")
                    proc.stdin.flush()
            if proc.wait(timeout=45) != 0 or len(records) != len(times) or not n:
                raise RuntimeError("Incomplete Gkeyll continuation")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=30)
    sources()
    publish(folder / "solver.log")
    return records
