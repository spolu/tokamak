"""Eight native cold trajectories. No integration code or campaign credentials here.

An external lease owner supplies the absolute deadline, stop check, and a durable
write-once sink. A failed lane retains its log and each complete diagnostic packet.
"""

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

from . import panel
from .panel import require


def encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def bundle(folder, tag, ny):
    """Preserve native headers plus all p1 coefficients; never copy distribution files."""
    dest = io.BytesIO()
    size = 36 * ny * 16 * 8 * 8
    with tarfile.open(fileobj=dest, mode="w") as tar:
        for name in panel.names(tag):
            path = folder / name
            require(
                not path.is_symlink() and size < path.stat().st_size <= size + 65536,
                "invalid diagnostic size",
            )
            raw = path.read_bytes()
            require(raw[:5] == b"gkyl0", "not a DG diagnostic")
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            info.mode = 0o400
            tar.addfile(info, io.BytesIO(raw))
    return dest.getvalue()


def smi(query, names):
    cmd = ["nvidia-smi", f"--query-{query}={names}", "--format=csv,noheader,nounits"]
    lines = subprocess.check_output(cmd, text=True, timeout=12).splitlines()
    return [tuple(s.strip() for s in line.split(",")) for line in lines if line.strip()]


def devices(rows):
    out = []
    for i, (index, uuid, name, cap, total, free, driver) in enumerate(rows):
        require(
            int(index) == i
            and re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uuid)
            and "H100" in name
            and cap == "9.0"
            and int(total) >= 78000
            and int(free) >= 76000
            and int(driver.split(".")[0]) >= 570,
            "unexpected GPU",
        )
        out.append(uuid)
    require(len(out) == len(set(out)) == len(panel.PANEL), "eight distinct GPUs required")
    return out


def environment(home, kit, arm, device):
    roots = [
        kit / panel.library(arm),
        kit / "cuda/lib",
        kit / "deps/blas/lib",
        kit / "deps/superlu/lib",
    ]
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(home),
        "LD_LIBRARY_PATH": os.pathsep.join(map(str, roots)),
        "CUDA_VISIBLE_DEVICES": device,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "TCV_ARM": arm,
    }


def preflight(kit, scratch):
    require(shutil.disk_usage(scratch).free >= 40_000_000_000, "insufficient scratch")
    for path, sha in panel.PINS.items():
        with (kit / path).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == sha, "binary changed")
    rows = smi("gpu", "index,uuid,name,compute_cap,memory.total,memory.free,driver_version")
    uuids = devices(rows)
    require(not smi("compute-apps", "pid,gpu_uuid"), "occupied device")
    links = {}
    for arm in ("base", "seam"):
        env = environment(scratch, kit, arm, uuids[0])
        txt = subprocess.check_output(
            ["ldd", "-r", kit / "pilot"], env=env, stderr=subprocess.STDOUT, text=True, timeout=30
        )
        require("not found" not in txt and "undefined symbol" not in txt, "unresolved symbols")
        for lib, where in (
            ("libg0gyrokinetic.so", arm),
            ("libcudss.so.0", "cuda/lib"),
            ("libcublas.so.12", "cuda/lib"),
            ("libcublasLt.so.12", "cuda/lib"),
            ("libopenblas.so.0", "deps/blas/lib"),
            ("liblapacke.so.3", "deps/blas/lib"),
        ):
            require(f"{lib} => {kit / where / lib} " in txt, "wrong dynamic library")
        links[arm] = txt
    return {"gpus": rows, "libraries": links, "sha256": panel.PINS}


class Trajectory:
    def __init__(self, key, uuid, kit, scratch):
        self.sid, self.arm = key
        self.name = panel.lane(*key)
        self.folder = scratch / self.name
        self.folder.mkdir(mode=0o700)
        self.uuid = uuid
        self.clock = panel.Clock(*key)
        self.seen = False
        self.records = []
        self.done = False
        self.elapsed = 0.0
        self.error = ""
        self.offset = 0
        self.log = self.folder / "solver.log"
        self.start = time.monotonic()
        with self.log.open("xb") as f:
            self.proc = subprocess.Popen(
                [kit / "pilot", *panel.command(*key)],
                cwd=self.folder,
                stdin=subprocess.DEVNULL,
                env=environment(self.folder, kit, self.arm, uuid),
                stdout=f,
                stderr=subprocess.STDOUT,
            )

    def stop(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=30)

    def update(self, emit):
        """Read only complete log lines. The probe write follows the STEP print."""
        status = self.proc.poll()
        self.elapsed = time.monotonic() - self.start
        require(self.log.stat().st_size <= 32 * 2**20, "excessive solver output")
        with self.log.open("rb") as f:
            f.seek(self.offset)
            for raw in f:
                if not raw.endswith(b"\n"):
                    break
                self.offset += len(raw)
                self.clock.event(raw.decode())
        # A subsequent step or the terminal marker certifies that a probe writer returned.
        for tag, clock in self.clock.samples[len(self.records) :]:
            if (
                tag > 10000
                and tag - 10000 == self.clock.steps
                and not self.clock.ended
                and status is None
            ):
                break
            raw = bundle(self.folder, tag, 48 if self.arm == "y48" else 24)
            emit(f"{self.name}/{tag:05}.tar", raw)
            self.records.append(
                {"tag": tag, "time_s": clock, "sha256": digest(raw), "elapsed_s": self.elapsed}
            )
            print(
                self.name,
                "sample",
                tag,
                "us",
                clock * 1.0e6,
                "elapsed_s",
                round(self.elapsed, 2),
                flush=True,
            )
        if status is not None:
            self.done = True
            if status or not self.clock.complete():
                self.error = self.error or "solver exit or incomplete clock"

    def receipt(self, emit):
        raw = self.log.read_bytes()
        emit(self.name + "/solver.log", raw)
        return {
            "argv": panel.command(self.sid, self.arm),
            "library": panel.library(self.arm),
            "exit": self.proc.returncode,
            "error": self.error,
            "pid": self.proc.pid,
            "device": self.uuid,
            "resident": self.seen,
            "elapsed_s": self.elapsed,
            "steps": self.clock.steps,
            "last_s": self.clock.now,
            "log": digest(raw),
            "samples": self.records,
            "complete": self.done
            and not self.error
            and self.seen
            and self.clock.complete()
            and self.proc.returncode == 0
            and len(self.records) == len(panel.TAGS),
        }


def verify_residents(lanes, rows):
    assigned = {(str(job.proc.pid), job.uuid) for job in lanes}
    require(len(set(rows)) == len(rows) and set(rows) <= assigned, "unexpected GPU assignment")
    for job in lanes:
        if (str(job.proc.pid), job.uuid) in rows:
            job.seen = True


def run(kit, scratch, deadline, guard, emit):
    """One invocation in a fresh directory, never resume or replace individual lanes."""
    kit = Path(kit).resolve()
    scratch = Path(scratch).resolve()
    guard()
    require(300 < deadline - time.time() < 10 * 3600, "missing or unbounded solver lease")
    scratch.mkdir(mode=0o700)
    runtime = preflight(kit, scratch)
    emit("runtime.json", encode(runtime))
    lanes = []
    try:
        for key, uuid in zip(panel.PANEL, devices(runtime["gpus"]), strict=True):
            guard()
            lanes.append(Trajectory(key, uuid, kit, scratch))
        last = 0.0
        while not all(job.done for job in lanes):
            guard()
            if time.time() >= deadline:
                for job in lanes:
                    if not job.done and job.proc.poll() is None:
                        job.stop()
                        job.error = "solver time limit"
            now = time.monotonic()
            if now - last >= 60 or not all(job.done or job.seen for job in lanes):
                verify_residents(lanes, smi("compute-apps", "pid,gpu_uuid"))
                print(
                    "progress",
                    [(job.name, job.clock.steps, round(job.clock.now * 1.0e6, 4)) for job in lanes],
                    flush=True,
                )
                last = now
            for job in lanes:
                if job.done:
                    continue
                try:
                    job.update(emit)
                    if not job.seen and job.elapsed > 300 and not job.done:
                        raise ValueError("unverified GPU residence")
                except (ValueError, FileNotFoundError) as exc:
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.stop()
                    job.done = True
            if not all(job.done for job in lanes):
                time.sleep(2)
    finally:
        for job in lanes:
            job.stop()
    reports = {job.name: job.receipt(emit) for job in lanes}
    report = {"runtime": digest(encode(runtime)), "lanes": reports}
    emit("report.json", encode(report))
    return all(r["complete"] for r in reports.values())
