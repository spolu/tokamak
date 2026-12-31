"""One CPU invocation, four continuations; no resets, retry jobs or kinetic data."""

import itertools
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from gyrofluid.limiter.run import _file, _guard, _sync, digest

PANEL = (
    ("00194", "radial", 5, 659),
    ("00222", "radial", 7, 534),
    ("00194", "cold", 1, 659),
    ("00222", "cold", 1, 534),
)
LIMIT = 87500
SUB = 1000
N = 36 * 16 * 24 * 8
PLANE = 36 * 24 * 11 * 8
FLAGS = (
    "-std=c++17",
    "-O3",
    "-march=native",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-DGF_TEST",
    "-DGF_DRIVE_Y=24",
    "-DFFTW",
)


def name(job):
    return "_".join(job[:2])


def paths(job):
    return (
        Path("input") / (name(job) + ".bin"),
        Path("geometry") / (job[0] + ".bin"),
        Path("input") / (name(job) + "_clock.bin"),
    )


def clocks(job, content):
    values = [float(s) for s in content.splitlines()]
    if (
        job not in PANEL
        or len(values) != job[3] - job[2] + 1
        or not all(abs(t - 2e-6 * i) < 1e-7 for i, t in enumerate(values, job[2]))
        or not all(1.98e-6 < v - u < 2.02e-6 for u, v in itertools.pairwise(values))
    ):
        raise ValueError("unexpected archive clocks")
    return values


def preflight(out):
    _guard(out, Path(__file__).parent, Path("input"), Path("geometry"))
    if out.is_symlink() or any(out.iterdir()):
        raise ValueError("not a fresh output directory")
    for folder in (Path("input"), Path("geometry")):
        expected = {p for j in PANEL for p in paths(j) if p.parent == folder}
        if folder.is_symlink() or set(folder.iterdir()) != expected:
            raise ValueError("unexpected manifest")
    for job in PANEL:
        state, geometry, schedule = paths(job)
        _file(state, 36 * 16 * 20 * 8 + 2 * N * 4 * 8)
        _file(geometry, (36 * 16 * 20 * 9 + 36 * 17 * 3) * 8)
        _file(schedule)
        clocks(job, schedule.read_bytes())
        with state.open("rb") as f, geometry.open("rb") as g:
            if f.read(36 * 16 * 20 * 8) != g.read(36 * 16 * 20 * 8):
                raise ValueError("geometry mismatch")


def outputs(code):
    return {"cuts.f64", "trace.csv", "origin.f64", "run.log"} | {
        0: {"final.f64", "potential.f64"},
        3: {"failure.f64"},
        4: {"timeout.f64"},
    }[code]


def execute(out, exe, job, deadline):
    folder = out / name(job)
    files = [*paths(job), exe]
    _guard(folder)
    folder.mkdir()
    pins = [digest(f) for f in files]
    seconds = int(deadline - time.monotonic())
    if not 1 <= seconds <= LIMIT:
        raise ValueError("insufficient time")
    t = time.monotonic()
    print("start", name(job), seconds, flush=True)
    with (folder / "run.log").open("xb") as log:
        proc = subprocess.run(
            [exe, *(f.resolve() for f in files[:3]), str(seconds)],
            cwd=folder,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=seconds + 100,
            check=False,
        )
    code = proc.returncode
    if code not in (0, 3, 4) or {p.name for p in folder.iterdir()} != outputs(code):
        raise ValueError("invalid terminal state")
    if [digest(f) for f in files] != pins:
        raise ValueError("input changed")
    hashes = {p.name: digest(p) for p in folder.iterdir()}
    record = {
        "request": job,
        "inputs": pins[:3],
        "binary": pins[3],
        "exit": code,
        "outputs": hashes,
        "budget_s": seconds,
        "elapsed_s": time.monotonic() - t,
    }
    receipt = folder / "receipt.json"
    with receipt.open("x") as f:
        json.dump(record, f, sort_keys=True)
    for p in (receipt, folder, out):
        _sync(p)
    print("end", name(job), code, round(record["elapsed_s"], 2), flush=True)
    return code


def main():
    deadline = time.monotonic() + LIMIT
    out = Path(os.environ["OUT"]).resolve()
    preflight(out)
    exe = Path("atlas").resolve()
    if exe.exists():
        raise ValueError("duplicate invocation")
    subprocess.run(
        ["g++", *FLAGS, Path(__file__).with_name("evolve.cpp"), "-lfftw3", "-o", exe], check=True
    )
    print("preflight", digest(exe), flush=True)
    with ThreadPoolExecutor(len(PANEL)) as pool:
        futures = [pool.submit(execute, out, exe, j, deadline) for j in PANEL]
        while wait(futures, timeout=90).not_done:
            for job in PANEL:
                p = out / name(job) / "trace.csv"
                _guard(p)
                if p.is_file():
                    lines = p.read_text().splitlines()
                    if len(lines) > 1:
                        print("last saved", name(job), *lines[-1].split(",")[:4], flush=True)
        codes = [f.result() for f in futures]
    print("terminal", *codes, flush=True)
    return int(any(codes))


if __name__ == "__main__":
    raise SystemExit(main())
