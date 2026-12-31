"""One CPU hierarchy panel. No E0 store, forecast inputs or restart logic here."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(job):
    name, order, sub, _, _ = job
    return f"{name}_{order:02}_{sub}"


def roster(jobs, *, orders=(4, 6, 9, 12)):
    if orders not in ((4, 6, 9, 12), (9, 12)):
        raise ValueError("unapproved moment panel")
    expected = {
        f"{sid}_{test}_{order:02}_{sub}"
        for sid in ("00194", "00222")
        for test in ("cold", "growth", "early")
        for order in orders
        for sub in (250, 500)
    }
    if len(jobs) != len(expected) or {key(q) for q in jobs} != expected:
        raise ValueError("invalid jobs")
    for name, _, _, frames, interval in jobs:
        if not (1.98e-6 < interval < 2.02e-6 and math.isfinite(interval)):
            raise ValueError("invalid interval")
        if name.endswith("_cold"):
            if frames != 8 or interval != 2e-6:
                raise ValueError("cold timing")
        elif frames != 1:
            raise ValueError("challenge timing")
    return sorted(jobs, key=lambda q: q[1] * q[2] * q[3], reverse=True)


def solve(job):
    folder = Path(os.environ["OUT"]) / key(job)
    folder.mkdir(exist_ok=False)
    initial = Path("input", job[0] + ".bin").resolve()
    binary = Path("evolve").resolve()
    print("start", key(job), flush=True)
    t = time.monotonic()
    with (folder / "run.log").open("xb") as out:
        p = subprocess.run(
            [binary, initial, *map(str, job[1:])],
            cwd=folder,
            stdout=out,
            stderr=subprocess.STDOUT,
            check=False,
        )
    receipt = {
        "request": job,
        "input": digest(initial),
        "binary": digest(binary),
        "elapsed_s": time.monotonic() - t,
        "exit": p.returncode,
        "outputs": {f.name: digest(f) for f in folder.iterdir() if f.is_file()},
    }
    (folder / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))
    print("end", key(job), p.returncode, round(receipt["elapsed_s"], 2), flush=True)
    return p.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corrected", action="store_true", help="Only the 24 changed high-order trials"
    )
    args = parser.parse_args()
    jobs = roster(
        json.loads(Path("input/jobs.json").read_bytes()),
        orders=(9, 12) if args.corrected else (4, 6, 9, 12),
    )
    here = Path(__file__).parent
    flags = ["g++", "-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror", "-DFFTW"]
    for entry in ("check", "evolve"):
        subprocess.run([*flags, here / (entry + ".cpp"), "-lfftw3", "-o", entry], check=True)
    for packet in sorted(Path("input").glob("*.bin")):
        subprocess.run(["./check", packet], check=True)
    print("preflight complete", len(jobs), flush=True)
    with ThreadPoolExecutor(8) as pool:
        ok = list(pool.map(solve, jobs))
    print("finished", sum(ok), "/", len(ok), flush=True)
    return all(ok)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
