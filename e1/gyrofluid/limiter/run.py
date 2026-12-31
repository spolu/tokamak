"""Single-use CPU limiter panel. Standalone worker; no targets, retries or external data."""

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
    return ("cold",) if tag == 0 else ("native", "ends", "radial", "flat", "rule")


WEIGHTED = {"wet": "native", "wend": "ends", "wrad": "radial"}


def schemes(sid, arm):
    if arm == "native" and sid == "00222":
        return ("native", "wet")
    if arm == "ends":
        return ("ends", "wend")
    if arm == "radial":
        return ("radial", "wrad")
    return (arm,)


def orders(arm):
    return (6,) if arm in ("flat", "rule", "wend", "wrad") else (4, 6)


def steps(tag):
    return (1000,) if tag == 0 else (1000, 2000)


def reject(sid, arm):
    return sid == "00194" and arm == "native"


def stem(job):
    return "_".join(map(str, [*job[:3], WEIGHTED.get(job[3], job[3])]))


def name(job):
    return "_".join(map(str, job[:6]))


def expected():
    return [
        (s, y, t, a, k, n)
        for s, y in GRIDS
        for t in frames(s, y)
        for arm in arms(t)
        for a in schemes(s, arm)
        for k in orders(a)
        for n in steps(t)
    ]


def roster(jobs):
    allowed = {q for q in expected() if not reject(q[0], q[3])}
    if len(jobs) != 112 or len(jobs) != len(allowed):
        raise ValueError("not the frozen limiter panel")
    clocks = {}
    for job in jobs:
        if (
            len(job) != 7
            or tuple(map(type, job)) != (str, int, int, str, int, int, float)
            or tuple(job[:6]) not in allowed
        ):
            raise ValueError("not the frozen limiter panel")
        allowed.remove(tuple(job[:6]))
        sid, ny, tag, _, _, _, dt = job
        if not (1.98e-6 < dt < 2.02e-6 and dt == clocks.setdefault((sid, ny, tag), dt)):
            raise ValueError("unexpected interval")
    return sorted(jobs, key=lambda q: q[1] * q[4] * q[5], reverse=True)


def _guard(*paths):
    # Match gyrofluid.inputs.guard without shipping the data stack to the worker.
    for path in paths:
        path = path.absolute()
        for folder in (path, *path.parents):
            if any(os.path.lexists(folder / k) for k in ("HOLD", "STOP")):
                raise RuntimeError(f"Stopped: {folder}")


def _file(path, size=None):
    _guard(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"invalid file: {path}")
    length = path.stat().st_size
    if not length or (size is not None and length != size):
        raise ValueError(f"invalid size: {path}")


def digest(path):
    _file(path)
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _outputs(folder, job, status):
    if status not in (0, 3):
        raise ValueError("unexpected solver exit")
    field = 36 * 16 * job[1] * 8 * 8
    state = 2 * field * job[4]
    sizes = {"run.log": None, "trace.csv": None, "modes.csv": None, "origin.f64": field}
    if status == 0:
        sizes.update({"final.f64": state, "potential.f64": field})
    else:
        sizes["failure.f64"] = state
    _guard(folder)
    if {p.name for p in folder.iterdir()} != sizes.keys():
        raise ValueError("unexpected solver outputs")
    hashes = {}
    for key, size in sizes.items():
        path = folder / key
        _file(path, size)
        _sync(path)
        hashes[key] = digest(path)
    return hashes


def solve(job, *, geometric=False):
    folder = Path(os.environ["OUT"]) / name(job)
    initial = Path("input", stem(job) + ".bin").absolute()
    exe = Path("evolve" + str(job[1])).absolute()
    _guard(Path(__file__).parent, folder)
    source, binary = digest(initial), digest(exe)
    extra = []
    if geometric:
        material = Path("geometry", job[0] + ".bin").absolute()
        static = digest(material)
        extra.append(material)
    folder.mkdir(exist_ok=False)
    print("start " + name(job), flush=True)
    clock = time.monotonic()
    with (folder / "run.log").open("xb") as log:
        proc = subprocess.run(
            [
                exe,
                initial,
                *map(str, job[4:]),
                "pressure" if job[3] in WEIGHTED else "equal",
                *extra,
            ],
            cwd=folder,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if source != digest(initial) or binary != digest(exe):
        raise ValueError("solver input changed")
    row = {
        "request": job,
        "input": source,
        "binary": binary,
        "elapsed_s": time.monotonic() - clock,
        "exit": proc.returncode,
        "outputs": _outputs(folder, job, proc.returncode),
    }
    if geometric:
        if digest(material) != static:
            raise ValueError("geometry changed")
        row["geometry"] = static
    receipt = folder / "receipt.json"
    _guard(receipt)
    raw = json.dumps(row, sort_keys=True).encode()
    with receipt.open("xb") as f:
        f.write(raw)
    _sync(receipt)
    _sync(folder)
    _sync(folder.parent)
    if receipt.read_bytes() != raw:
        raise ValueError("receipt changed")
    print(f"end {name(job)} {row['exit']} {row['elapsed_s']:.2f}", flush=True)
    return row["exit"]


def _preflight():
    folder = Path("input")
    out = Path(os.environ["OUT"])
    _guard(Path(__file__).parent, folder, out)
    if folder.is_symlink() or out.is_symlink() or any(out.iterdir()):
        raise ValueError("unexpected worker directory")
    manifest = folder / "jobs.json"
    _file(manifest)
    jobs = roster(json.loads(manifest.read_bytes()))
    packets = {folder / (stem(job) + ".bin"): job[1] for job in jobs}
    if set(folder.iterdir()) != {manifest, *packets}:
        raise ValueError("unexpected packet set")
    for path, ny in packets.items():
        _file(path, 36 * 16 * (20 + 2 * ny * 8 * 6) * 8)
    return jobs


def main(*, geometric=False, positive=False):
    jobs = _preflight()
    here = Path(__file__).parent
    if geometric:
        here = here.parent / ("positive" if positive else "geometric")
        d = Path("geometry")
        _guard(d)
        if d.is_symlink() or set(d.iterdir()) != {d / (j[0] + ".bin") for j in jobs}:
            raise ValueError("geometry packet set")
        for p in d.iterdir():
            _file(p, (36 * 16 * 9 * 20 + 36 * 17 * 3) * 8)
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
            _guard(here, Path.cwd(), Path(os.environ["OUT"]))
            if os.path.lexists(entry + str(ny)):
                raise FileExistsError(entry + str(ny))
            subprocess.run(
                [*flags, here / (entry + ".cpp"), "-lfftw3", "-o", entry + str(ny)], check=True
            )
        for path in sorted(Path("input").glob(f"*_{ny}_*.bin")):
            _guard(here, path, Path(os.environ["OUT"]))
            args = [Path("geometry", path.stem.split("_")[0] + ".bin")] if geometric else []
            subprocess.run(["./check" + str(ny), path, *args], check=True)
    print("preflight complete", len(jobs), flush=True)
    if positive and not geometric:
        raise ValueError("the stage limiter requires a static geometric chart")
    with ThreadPoolExecutor(8) as pool:
        status = []
        cohorts = ([j for j in jobs if j[4] == width] for width in (4, 6)) if positive else (jobs,)
        for cohort in cohorts:
            if positive:
                print("moment order", cohort[0][4], len(cohort), flush=True)
            status.extend(pool.map(lambda j: solve(j, geometric=geometric), cohort))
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
