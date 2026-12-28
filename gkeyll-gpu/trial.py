"""One single-rank TCV pilot. No cloud credentials; the caller handles publication."""

import hashlib
import json
import math
import os
import subprocess
import time

import numpy as np

from e0 import native

STEM = "gkeyll_tcv_miller_scan_00225"
OPT = f"kappa=1.8,delta=-0.6,energy_srcCORE=500000.0,max_run_time=0,sim_name={STEM}"
# E3 stores the electron/ion pair for each moment, not four fields per species.
FIELDS = [f"{s}_{m}" for m in ("M0", "M1", "M2par", "M2perp") for s in ("elc", "ion")] + ["field"]
TIMERS = [
    "loop",
    "coll",
    "transport",
    "src",
    "moments",
    "field",
    "euler",
    "rk",
    "drag_e",
    "diff_e",
    "drag_i",
    "diff_i",
]


def require(test, why):
    if not test:
        raise ValueError(why)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def observe(folder, frame, clock):
    fields = []
    for key in FIELDS:
        path = folder / f"{STEM}-{key}_{frame}.gkyl"
        require(not path.is_symlink() and 0 < path.stat().st_size < 1_000_000, "diagnostic size")
        raw = path.read_bytes()
        h = native.header(raw)
        native.validate(raw, h)
        require((h.kind, h.dtype, h.cells, h.components) == (1, "<f8", (36, 24, 16), 8), "DG grid")
        require(
            h.meta["time"] == clock
            and h.meta["frame"] == frame
            and h.meta["Git_commit_hash"] == "6362e2a19fa5"
            and h.meta["polyOrder"] == 1
            and h.meta["basisType"] == "serendipity",
            "DG header",
        )
        fields.append(np.frombuffer(raw, h.dtype, offset=h.offset).reshape(*h.cells, 8))
    dg = np.stack(fields)
    require(np.isfinite(dg).all(), "nonfinite DG field")
    return dg


def relative(dg, ref):
    require(dg.shape == ref.shape == (9, 36, 24, 16, 8), "reference shape")
    axes = (1, 2, 3, 4)
    return np.sqrt(np.sum((dg - ref) ** 2, axis=axes) / np.sum(ref**2, axis=axes))


def verify_step(values, n, now, start, target):
    index, *rest = values
    t, guess, cap, actual = map(float, rest)
    require(
        int(index) == n and math.isfinite(guess) and (n != 1 or guess == target - start), "dt proposal"
    )
    require(
        0 < actual <= cap == min(guess, target - now) and now < t == now + actual <= target, "clock"
    )
    return t, cap < guess


def verify_work(values, count):
    steps, rhs, two, three, flux = map(int, values)
    require(
        steps == count > 0 and 0 <= three <= two and rhs == 3 * steps + 2 * two + three, "RK accounting"
    )
    require(flux == 2 * rhs, "two flux calls per RHS")
    return {"steps": steps, "rhs": rhs, "stage2": two, "stage3": three, "flux_calls": flux}


def verify_grids(values, mode, rhs):
    require(mode in (20, 21, 22), "not a combined trial")
    counters = list(map(int, values))
    small = 2 * rhs if mode != 20 else 0
    audited = 2 * rhs if mode == 22 else 0
    require(counters == [mode, small, audited], "grid dispatch")
    return counters


def verify_diffusion(values, mode, rhs):
    # Both H100-03 arms use the H100-02 direct operator (11); audit uses 12.
    mode = {20: 11, 21: 11, 22: 12}.get(mode, mode)
    require(mode in (10, 11, 12), "not an evolution trial")
    direct = rhs if mode != 10 else 0
    checked = rhs if mode == 12 else 0
    counters = list(map(int, values))
    require(counters == [mode, rhs, rhs, direct, direct, checked, checked], "diffusion dispatch")
    return counters


def run(home, job, gpu, mode, limit, times, publish, profiler=()):
    combined = (mode, limit) in {(20, 0), (21, 0), (22, 12)}
    evolution = combined or (mode, limit) in {(10, 0), (11, 0), (12, 12)}
    require(evolution or (mode in (0, 1) and limit in (0, 12, 40)), "mode or step limit")
    require(not (evolution and profiler), "no profiling in matched diffusion experiment")
    warm = 8 if limit and not evolution else 0
    start, target = times
    folder = home / job
    require(folder.name == job and job not in ("", ".", ".."), "job directory")
    folder.mkdir(mode=0o700)
    runtime = home / "runtime"
    for sp in ("elc", "ion"):
        os.link(home / (sp + ".bin"), folder / f"{STEM}-{sp}_505.gkyl")
    (folder / "pilot.txt").write_text(f"{mode} {limit} {start:.17g} {target:.17g}\n")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        LD_LIBRARY_PATH=str(runtime) + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
        NSYS_NVTX_PROFILER_REGISTER_ONLY="0",
    )
    args = [*profiler, str(runtime / "bench"), "-g", "-r", "505", "-o", OPT]
    result = {"job": job, "mode": mode, "limit": limit, "profiled": bool(profiler), "replay": []}
    n = caps = 0
    now = window = start
    ready = done = False
    wall = time.monotonic()
    log = folder / "solver.log"
    with (
        log.open("x") as out,
        subprocess.Popen(
            args,
            cwd=folder,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as proc,
    ):
        try:
            for line in proc.stdout:
                out.write(line)
                if not line.startswith("PILOT "):
                    continue
                _, event, *v = line.split()
                if event == "replay":
                    i, ok, stock, grid = v
                    require(not ready and int(i) == len(result["replay"]) and ok == "1", "flux parity")
                    require(all(0 < float(t) < 60 for t in (stock, grid)), "flux timing")
                    result["replay"].append([float(stock), float(grid)])
                elif event == "ready":
                    require(
                        not ready
                        and len(result["replay"]) == 2
                        and list(map(float, v)) == [mode, limit, start],
                        "start",
                    )
                    result["init_s"] = time.monotonic() - wall
                    initial = observe(folder, 505, start)
                    gap = relative(initial, np.load(home / "reference.npy", allow_pickle=False))
                    require(np.all(gap < 1e-10), "H100 start mismatch")
                    result["initial_l2"] = gap.tolist()
                    np.save(folder / "initial.npy", initial, allow_pickle=False)
                    publish(job, folder / "initial.npy")  # Must finish independent readback before GO.
                    result["ack_s"] = time.monotonic() - wall - result["init_s"]
                    proc.stdin.write("505\n")
                    proc.stdin.flush()
                    ready = True
                elif event == "step":
                    require(
                        ready and "rhs" not in result and not done and n < (limit or 3000),
                        "unexpected step",
                    )
                    n += 1
                    now, capped = verify_step(v, n, now, start, target)
                    caps += capped
                    if n == warm:
                        window = now
                elif event == "counters":
                    require("rhs" not in result, "duplicate counters")
                    result.update(verify_work(v, n - warm))
                elif event == "timers":
                    timers = dict(zip(TIMERS, map(float, v), strict=True))
                    require(
                        "rhs" in result
                        and "timers" not in result
                        and all(0 < t < 3600 for t in timers.values()),
                        "timers",
                    )
                    split = sum(timers[k] for k in ("drag_e", "drag_i", "diff_e", "diff_i"))
                    require(split <= timers["coll"] * 1.00001 <= timers["loop"], "LBO time accounting")
                    result["timers"] = timers
                elif event == "diffusion":
                    require(evolution and "timers" in result and "diffusion" not in result, "dispatch")
                    result["diffusion"] = verify_diffusion(v, mode, result["rhs"])
                elif event == "grids":
                    require(combined and "diffusion" in result and "grids" not in result, "grids")
                    result["grids"] = verify_grids(v, mode, result["rhs"])
                elif event == "done":
                    require(
                        ready
                        and not done
                        and "rhs" in result
                        and "timers" in result
                        and ("diffusion" in result) == evolution
                        and ("grids" in result) == combined,
                        "termination",
                    )
                    frame, t = v
                    require(
                        float(t) == now and int(frame) == (900000 + limit if limit else 506), "endpoint"
                    )
                    require(n == limit if limit else now == target, "short execution")
                    result.update(
                        caps=caps,
                        elapsed_us=(now - window) * 1e6,
                        final_s=now,
                        wall_s=time.monotonic() - wall,
                    )
                    done = True
                else:
                    raise ValueError("unexpected pilot record")
                out.flush()
            require(
                proc.wait(timeout=180 if evolution else 45) == 0 and done,
                "solver failed or missing endpoint",
            )
        except BaseException:
            proc.kill()
            raise
    final = observe(folder, int(frame), now)
    np.save(folder / "final.npy", final, allow_pickle=False)
    result["log_sha256"] = digest(log)
    result["final_sha256"] = digest(folder / "final.npy")
    record = folder / "result.json"
    record.write_text(json.dumps(result, sort_keys=True, allow_nan=False))
    for item in (log, folder / "final.npy", record):
        publish(job, item)
    return result
