"""Single-use CPU panel: no target states, parameter selection, retries or external data."""

import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GRIDS = (("00194", 24), ("00194", 48), ("00222", 24), ("00222", 48))


def frames(sid, ny):
    return (0, 4) if sid == "00194" else ((0, 6) if ny == 24 else (0, 5, 6))


def arms(tag):
    return ("cold",) if tag == 0 else ("native", "contrast")


def steps(tag):
    return (1000,) if tag == 0 else (1000, 2000)


def reject(sid, arm):
    return sid == "00194" and arm == "native"


def stem(job):
    return "_".join(map(str, job[:4]))


def name(job):
    return "_".join(map(str, job[:6]))


def expected():
    return [
        (s, y, t, a, k, n)
        for s, y in GRIDS
        for t in frames(s, y)
        for a in arms(t)
        for k in (4, 6)
        for n in steps(t)
    ]


def roster(jobs):
    allowed = {q for q in expected() if not reject(q[0], q[3])}
    if len(jobs) != 40 or any(len(q) != 7 for q in jobs) or {tuple(q[:6]) for q in jobs} != allowed:
        raise ValueError("not the frozen spatial panel")
    clocks = {}
    for job in jobs:
        sid, ny, tag, _, _, _, dt = job
        if not (1.98e-6 < dt < 2.02e-6 and dt == clocks.setdefault((sid, ny, tag), dt)):
            raise ValueError("unexpected interval")
    return sorted(jobs, key=lambda q: q[1] * q[4] * q[5], reverse=True)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def solve(job):
    folder = Path(os.environ["OUT"]) / name(job)
    folder.mkdir(exist_ok=False)
    initial = Path("input", stem(job) + ".bin").resolve()
    exe = Path("evolve" + str(job[1])).resolve()
    print("start " + name(job), flush=True)
    clock = time.monotonic()
    with (folder / "run.log").open("xb") as log:
        proc = subprocess.run(
            [exe, initial, *map(str, job[4:])],
            cwd=folder,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    row = {
        "request": job,
        "input": digest(initial),
        "binary": digest(exe),
        "elapsed_s": time.monotonic() - clock,
        "exit": proc.returncode,
        "outputs": {p.name: digest(p) for p in folder.iterdir() if p.is_file()},
    }
    (folder / "receipt.json").write_text(json.dumps(row, sort_keys=True))
    print(f"end {name(job)} {row['exit']} {row['elapsed_s']:.2f}", flush=True)
    return row["exit"]


def main():
    jobs = roster(json.loads(Path("input/jobs.json").read_bytes()))
    here = Path(__file__).parent
    for ny in (24, 48):
        flags = [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DGF_TEST",
            f"-DGF_DRIVE_Y={ny}",
            "-DFFTW",
        ]
        for entry in ("evolve", "check"):
            subprocess.run(
                [*flags, here / (entry + ".cpp"), "-lfftw3", "-o", entry + str(ny)], check=True
            )
        for path in sorted(Path("input").glob(f"*_{ny}_*.bin")):
            subprocess.run(["./check" + str(ny), path], check=True)
    print("preflight complete", len(jobs), flush=True)
    with ThreadPoolExecutor(8) as pool:
        status = list(pool.map(solve, jobs))
    print(
        "attempted",
        len(status),
        "finished",
        status.count(0),
        "stopped",
        status.count(3),
        flush=True,
    )
    return int(any(x != 0 for x in status))


if __name__ == "__main__":
    raise SystemExit(main())
