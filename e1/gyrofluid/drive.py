"""Paired fluid mode response. No future Gkeyll data or fitted perturbations."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PILOTS = ("00194", "00222")
MODES = (2, 7, 11)
GRIDS = (24, 48, 96)
# Label: binormal count, RK substeps per nominal frame, initial amplitude, operator.
TESTS = {
    "base": (24, 250, 1e-6, "base"),
    "y48": (48, 250, 1e-6, "base"),
    "y96": (96, 250, 1e-6, "base"),
    "weak-x": (24, 250, 1e-6, "weak-x"),
    "weak-y": (24, 250, 1e-6, "weak-y"),
    "weak-z": (24, 250, 1e-6, "weak-z"),
    "shift": (24, 250, 1e-6, "shift"),
    "sealed": (24, 250, 1e-6, "sealed"),
    "small": (24, 250, 1e-8, "base"),
    "half": (24, 500, 1e-6, "base"),
    "flow": (24, 250, 1e-6, "flow"),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def roster():
    # Longest first. Two unforced axisymmetric sentinels for the numerical noise level.
    cases = [
        (sid, k, label, *params) for label, params in TESTS.items() for sid in PILOTS for k in MODES
    ]
    cases.extend((sid, 0, "null", 24, 250, 0.0, "base") for sid in PILOTS)
    return sorted(cases, key=lambda r: -r[3] * r[4])


def name(case):
    return f"{case[0]}-k{case[1]:02d}-{case[2]}"


def run(case, target):
    sid, k, _, ny, sub, amp, mode = case
    folder = Path(os.environ["OUT"]) / name(case)
    folder.mkdir(exist_ok=False)
    initial = Path("input", sid + ".bin").resolve()
    exe = Path(f"drive{ny}").resolve()
    before = time.monotonic()
    with (folder / "run.log").open("xb") as log:
        proc = subprocess.run(
            [exe, initial, str(k or 2), str(sub), str(amp), mode, target],
            cwd=folder,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.monotonic() - before
    info = {
        "settings": case,
        "target": target,
        "input": digest(initial),
        "binary": digest(exe),
        "elapsed": elapsed,
        "exit": proc.returncode,
        "files": {f.name: digest(f) for f in folder.iterdir()},
    }
    (folder / "receipt.json").write_text(json.dumps(info, sort_keys=True, allow_nan=False))
    print("done", name(case), proc.returncode, round(elapsed, 2), flush=True)
    return proc.returncode == 0


def main(target):
    build = Path(__file__).parent
    flags = ["g++", "-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror", "-DFFTW"]
    for ny in GRIDS:
        for unit in ("check", "drive"):
            exe = unit + str(ny)
            subprocess.run(
                [*flags, f"-DGF_DRIVE_Y={ny}", build / (unit + ".cpp"), "-lfftw3", "-o", exe],
                check=True,
            )
            if unit == "check":
                subprocess.run(["./" + exe], check=True)
    with ThreadPoolExecutor(8) as pool:
        jobs = [pool.submit(run, case, target) for case in roster()]
        outcomes = [job.result() for job in jobs]
        return all(outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("sector", "deck"))
    raise SystemExit(0 if main(parser.parse_args().target) else 1)
