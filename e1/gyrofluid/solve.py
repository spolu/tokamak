"""Small CPU job runner. Inputs are static geometry and the two frame-zero states only."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def solve(binary, source, dest, sid, substeps, frames, cap, work):
    folder = dest / f"{sid}-{substeps}-{cap:g}"
    folder.mkdir(exist_ok=False)
    initial = (source / (sid + ".bin")).resolve()
    print("start", folder.name, flush=True)
    t = time.monotonic()
    with (folder / "run.log").open("xb") as log:
        proc = subprocess.run(
            [binary, initial, str(substeps), str(frames), str(cap), "1.0", work],
            cwd=folder,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    result = {
        "case": sid,
        "substeps": substeps,
        "frames": frames,
        "cap_m": cap,
        "power_MW": 1.0,
        "work": work,
        "input": sha(initial),
        "binary": sha(binary),
        "elapsed_s": time.monotonic() - t,
        "exit": proc.returncode,
        "outputs": {f.name: sha(f) for f in folder.iterdir() if f.is_file()},
    }
    (folder / "receipt.json").write_text(json.dumps(result, sort_keys=True))
    print("done", folder.name, proc.returncode, round(result["elapsed_s"], 3), flush=True)
    return proc.returncode == 0


def main(args):
    build = Path(__file__).parent
    flags = ["g++", "-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror", "-DFFTW"]
    for entry in ("check", "four"):
        subprocess.run([*flags, build / (entry + ".cpp"), "-lfftw3", "-o", entry], check=True)
    subprocess.run(["./check"], check=True)
    rows = [
        (sid, step, cap, args.frames)
        for sid in args.cases
        for step in args.substeps
        for cap in args.cap
    ]
    if args.refine:
        if (
            args.substeps != [250]
            or args.frames != 1000
            or args.cap != [0.5]
            or not {"00194", "00222"} <= set(args.cases)
        ):
            raise ValueError("Wrong pilot refinement")
        rows.extend((sid, 500, 0.5, 125) for sid in ("00194", "00222"))
    if not 1 <= len(rows) <= 8 or len({row[:3] for row in rows}) != len(rows):
        raise ValueError("Invalid lanes")
    with ThreadPoolExecutor(len(rows)) as pool:
        jobs = [
            pool.submit(
                solve,
                Path("four").resolve(),
                Path("input"),
                Path(os.environ["OUT"]),
                sid,
                step,
                frames,
                cap,
                args.work,
            )
            for sid, step, cap, frames in rows
        ]
        outcomes = [job.result() for job in jobs]
        return all(outcomes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cases",
        nargs="+",
        required=True,
        choices=["00194", "00222", "00046", "00050", "00226", "00254"],
    )
    p.add_argument("--frames", type=int, required=True)
    p.add_argument("--work", choices=("face", "share", "orbit"), required=True)
    p.add_argument("--substeps", type=int, nargs="+", required=True)
    p.add_argument("--refine", action="store_true")
    p.add_argument("--cap", type=float, nargs="+", default=[0.5])
    raise SystemExit(0 if main(p.parse_args()) else 1)
