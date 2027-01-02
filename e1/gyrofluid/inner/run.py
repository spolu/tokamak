"""One CPU panel, no kinetic references, no retry after a refused update."""

import itertools
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from gyrofluid.atlas.run import FLAGS, PLANE, N
from gyrofluid.limiter.run import _file, _guard, _sync, digest

STARTS = (
    ("00194", "cold", 0),
    ("00222", "cold", 0),
    ("00194", "radial", 4),
    ("00222", "radial", 6),
)
PANEL = tuple(
    (*start, method, steps)
    for method, steps in (("V", 2000), ("G", 1000), ("V", 1000))
    for start in STARTS
)
LIMIT = 9000
LAST = 16


def name(job):
    return "_".join(map(str, job))


def paths(job):
    stem = name(job[:2])
    return (
        Path("input", stem + ".bin"),
        Path("geometry", job[0] + ".bin"),
        Path("input", stem + "_clock.bin"),
    )


def clocks(job, content):
    t = [float(v) for v in content.splitlines()]
    if (
        job[:3] not in STARTS
        or len(t) != LAST - job[2] + 1
        or not all(abs(v - i * 2e-6) < 1e-7 for i, v in enumerate(t, job[2]))
        or (not job[2] and t[0] != 0)
        or not all(1.98e-6 < b - a < 2.02e-6 for a, b in itertools.pairwise(t))
    ):
        raise ValueError("unapproved clocks")
    return t


def preflight(out, starts=STARTS, validate=clocks):
    _guard(out, Path(__file__).parent, Path("input"), Path("geometry"))
    if out.is_symlink() or any(out.iterdir()):
        raise ValueError("not a fresh directory")
    for folder in (Path("input"), Path("geometry")):
        expected = {p for job in starts for p in paths(job) if p.parent == folder}
        if folder.is_symlink() or set(folder.iterdir()) != expected:
            raise ValueError("unexpected inputs")
    for job in starts:
        packet, geo, times = paths(job)
        _file(packet, 36 * 16 * 20 * 8 + 2 * N * 6 * 8)
        _file(geo, (36 * 16 * 20 * 9 + 36 * 17 * 3) * 8)
        _file(times)
        validate(job, times.read_bytes())
        with packet.open("rb") as a, geo.open("rb") as b:
            if a.read(36 * 16 * 20 * 8) != b.read(36 * 16 * 20 * 8):
                raise ValueError("geometry")


def outputs(code, samples):
    always = {
        "run.log",
        "modes.csv",
        "trace.csv",
        "cuts.f64",
        "edge.f64",
        "density.f64",
        "origin.f64",
    }
    if samples > 1:
        always.add("handoff.f64")
    return (
        always | {0: {"final.f64", "potential.f64"}, 3: {"failure.f64"}, 4: {"timeout.f64"}}[code]
    )


def execute(out, exe, job, deadline, roster=PANEL, validate=clocks, members=outputs):
    if job not in roster:
        raise ValueError("unplanned interval")
    folder = out / name(job)
    files = [*paths(job), exe]
    _guard(folder)
    folder.mkdir()
    pins = [digest(f) for f in files]
    expected = len(validate(job, files[2].read_bytes()))
    start = time.monotonic()
    seconds = int(deadline - start)
    if not 0 < seconds <= LIMIT:
        raise ValueError("insufficient time")
    print(f"start {name(job)} {seconds}", flush=True)
    with (folder / "run.log").open("xb") as log:
        proc = subprocess.run(
            [exe, *(f.resolve() for f in files[:3]), job[3], str(job[4]), str(seconds)],
            cwd=folder,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=seconds + 100,
            check=False,
        )
    code = proc.returncode
    samples = len((folder / "trace.csv").read_bytes().splitlines()) - 1
    if (
        code not in (0, 3, 4)
        or not 1 <= samples <= expected
        or (code == 0) != (samples == expected)
        or {p.name for p in folder.iterdir()} != members(code, samples)
    ):
        raise ValueError("terminal files")
    _file(folder / "cuts.f64", samples * PLANE)
    _file(folder / "density.f64", samples * N)
    _file(folder / "edge.f64", samples * 16 * 24 * 8 * 9 * 8)
    if pins != [digest(f) for f in files]:
        raise ValueError("input drift")
    hashes = {p.name: digest(p) for p in folder.iterdir()}
    record = {
        "request": job,
        "inputs": pins[:3],
        "binary": pins[3],
        "exit": code,
        "outputs": hashes,
        "budget_s": seconds,
        "elapsed_s": time.monotonic() - start,
    }
    receipt = folder / "receipt.json"
    with receipt.open("x") as f:
        json.dump(record, f, sort_keys=True)
    for p in (receipt, folder, out):
        _sync(p)
    print(f"end {name(job)} {code} {samples} {record['elapsed_s']:.3f}", flush=True)
    return code


def launch(source, starts, roster, validate, members=outputs, *, layout=None):
    deadline = time.monotonic() + LIMIT
    out = Path(os.environ["OUT"]).resolve()
    preflight(out, starts, validate)
    exe = Path(source.parent.name).resolve()
    if exe.exists():
        raise ValueError("duplicate invocation")
    subprocess.run(["g++", *FLAGS, source, "-lfftw3", "-o", exe], check=True)
    print("preflight", digest(exe), flush=True)
    with ThreadPoolExecutor(8) as pool:
        futures = [
            pool.submit(
                execute, out, exe, j, deadline, roster, validate, layout(j) if layout else members
            )
            for j in roster
        ]
        while wait(futures, timeout=90).not_done:
            for job, future in zip(roster, futures, strict=True):
                path = out / name(job) / "trace.csv"
                _guard(path)
                if not future.done() and path.is_file():
                    rows = path.read_text().splitlines()
                    if len(rows) > 1:
                        print("last saved", name(job), *rows[-1].split(",")[:11], flush=True)
        codes = [f.result() for f in futures]
    print("terminal", *codes, flush=True)
    return int(any(codes))


def main():
    return launch(Path(__file__).with_name("evolve.cpp"), STARTS, PANEL, clocks)


if __name__ == "__main__":
    raise SystemExit(main())
