"""Bounded 00194 stock/observed pair. The lease owner supplies guard and storage."""

import hashlib
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

from gyrofluid.kinetic import execute, panel
from gyrofluid.kinetic.panel import require

FAILURES = (OSError, ValueError, RuntimeError, subprocess.SubprocessError)
ROLES = ("stock", "observed")
CASE = ("00194", "base")
TAGS = (0, 10001, 10010, 10050, 10100, 1, 2, 3, 4, 5)
LIBRARY = "base/libg0gyrokinetic.so"


class Clock(panel.Clock):
    """Keep the startup trigger and probe checks, but terminate at frame five."""

    def event(self, line):
        words = line.split()
        if words[:1] == ["COLD_END"]:
            require(
                not self.ended
                and self.frame == 5
                and len(words) == 4
                and int(words[1]) == self.steps
                and float(words[2]) == self.now
                and int(words[3]) == 6,
                "bad trajectory end",
            )
            self.ended = True
            return None
        if words[:1] == ["STEP"]:
            require(self.frame < 5, "step past frame five")
        return super().event(line)

    def complete(self):
        return (
            self.ended
            and self.calls == self.steps
            and self.rhs is not None
            and self.rhs >= 3 * self.steps
            and tuple(tag for tag, _ in self.samples) == TAGS
        )


def parse(text):
    clock = Clock(*CASE)
    for line in text.splitlines():
        clock.event(line)
    require(clock.complete(), "incomplete terminal clock")
    return clock


def devices(rows):
    uuids = []
    for i, (index, uuid, name, cap, total, free, driver) in enumerate(rows):
        require(
            int(index) == i
            and re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uuid)
            and re.search(r"\bH100\b", name)
            and cap == "9.0"
            and 78000 <= int(total) <= 84000
            and 76000 <= int(free) <= int(total)
            and int(driver.split(".")[0]) >= 570,
            "unexpected GPU",
        )
        uuids.append(uuid)
    require(len(uuids) == len(set(uuids)) == len(ROLES), "two distinct GPUs required")
    return uuids


def _environment(folder, kit, role, uuid):
    env = execute.environment(folder, kit, "base", uuid)
    env.update(TCV_TRACE="1" if role == "observed" else "0", OMP_NUM_THREADS="8")
    return env


def preflight(kit, scratch):
    kit = Path(kit).resolve()
    require(shutil.disk_usage(scratch).free >= 40_000_000_000, "insufficient scratch")
    hashes = {}
    for path in ("pilot", LIBRARY):
        with (kit / path).open("rb") as f:
            hashes[path] = hashlib.file_digest(f, "sha256").hexdigest()
    require(hashes[LIBRARY] == panel.PINS[LIBRARY], "base library changed")
    rows = execute.smi("gpu", "index,uuid,name,compute_cap,memory.total,memory.free,driver_version")
    uuids = devices(rows)
    require(not execute.smi("compute-apps", "pid,gpu_uuid"), "occupied device")
    txt = subprocess.check_output(
        ["ldd", "-r", kit / "pilot"],
        env=_environment(scratch, kit, "stock", uuids[0]),
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )
    require("not found" not in txt and "undefined symbol" not in txt, "unresolved symbols")
    for lib, where in (
        ("libg0gyrokinetic.so", "base"),
        ("libcudss.so.0", "cuda/lib"),
        ("libcublas.so.12", "cuda/lib"),
        ("libcublasLt.so.12", "cuda/lib"),
        ("libopenblas.so.0", "deps/blas/lib"),
        ("liblapacke.so.3", "deps/blas/lib"),
    ):
        require(f"{lib} => {kit / where / lib} " in txt, "wrong dynamic library")
    return {"gpus": rows, "libraries": {"base": txt}, "sha256": hashes}


class _Lane(execute.Trajectory):
    """Reuse startup's incremental log reader, probe write barrier and packet bundler."""

    def __init__(self, role, scratch):
        self.name = role
        self.folder = scratch / role
        self.log = self.folder / "solver.log"
        self.arm = "base"
        self.clock = Clock(*CASE)
        self.records = []
        self.seen = self.done = False
        self.offset = 0
        self.elapsed = 0.0
        self.error = ""
        self.uuid = self.proc = self.timer = None

    def launch(self, kit, uuid, deadline):
        self.uuid = uuid
        self.folder.mkdir(mode=0o700)
        self.start = time.monotonic()
        with self.log.open("xb") as f:
            self.proc = subprocess.Popen(
                [kit / "pilot", *panel.command(*CASE)],
                cwd=self.folder,
                stdin=subprocess.DEVNULL,
                env=_environment(self.folder, kit, self.name, uuid),
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        # The sink or guard can block across the deadline. Don't rely on the poll loop.
        self.timer = threading.Timer(deadline - time.time(), self.expire)
        self.timer.daemon = True
        self.timer.start()

    def expire(self):
        if self.proc.poll() is None:
            self.error = "solver time limit"
            self.proc.kill()

    def finish(self, error=""):
        self.error = self.error or error
        if self.proc is not None:
            self.stop()
            if not self.done:
                self.elapsed = time.monotonic() - self.start
            if not self.seen:
                self.error = self.error or "unverified GPU residence"
        if self.timer is not None:
            self.timer.cancel()
        self.done = True

    def receipt(self, publish):
        log = None
        if self.proc is not None:
            try:
                raw = self.log.read_bytes()
                log = execute.digest(raw)
                publish(self.name + "/solver.log", raw)
            except FAILURES as exc:
                self.error = self.error or f"solver.log: {exc}"
        complete = (
            not self.error
            and self.seen
            and self.proc.returncode == 0
            and self.clock.complete()
            and len(self.records) == len(TAGS)
        )
        return {
            "status": "complete" if complete else "failed",
            "complete": complete,
            "argv": panel.command(*CASE),
            "library": "base",
            "exit": self.proc.returncode if self.proc else None,
            "error": self.error,
            "pid": self.proc.pid if self.proc else None,
            "device": self.uuid,
            "resident": self.seen,
            "elapsed_s": self.elapsed,
            "steps": self.clock.steps,
            "last_s": self.clock.now,
            "calls": self.clock.calls,
            "rhs": self.clock.rhs,
            "log": log,
            "samples": self.records,
        }


def _monitor(lanes, deadline, guard, publish):
    started = [job for job in lanes if job.proc is not None]
    last = -float("inf")
    while not all(job.done for job in lanes):
        guard()
        if time.time() >= deadline:
            for job in started:
                job.expire()
        now = time.monotonic()
        progress = now - last >= 60
        if progress or not all(job.done or job.seen for job in started):
            execute.verify_residents(started, execute.smi("compute-apps", "pid,gpu_uuid"))
        if progress:
            print("progress", [(j.name, j.clock.steps, j.clock.now) for j in lanes], flush=True)
            last = now
        for job in started:
            if job.done:
                continue
            try:
                job.update(publish)
                if not job.seen and job.elapsed > 300:
                    raise ValueError("unverified GPU residence")
            except FAILURES as exc:
                job.finish(f"{type(exc).__name__}: {exc}")
        if not all(job.done for job in lanes):
            time.sleep(min(2, max(0, deadline - time.time())))


def run(kit, scratch, deadline, guard, publish):
    """One fresh pair, no retries. A lane failure does not replace or stop its peer."""
    kit = Path(kit).resolve()
    scratch = Path(scratch).resolve()
    lanes = [_Lane(role, scratch) for role in ROLES]
    runtime = None
    error = ""
    try:
        guard()
        require(300 < deadline - time.time() < 10 * 3600, "missing or unbounded solver lease")
        scratch.mkdir(mode=0o700)
        info = preflight(kit, scratch)
        raw = execute.encode(info)
        runtime = execute.digest(raw)
        publish("runtime.json", raw)
        for job, uuid in zip(lanes, devices(info["gpus"]), strict=True):
            guard()
            require(time.time() < deadline, "solver time limit")
            try:
                job.launch(kit, uuid, deadline)
            except FAILURES as exc:
                job.finish(f"{type(exc).__name__}: {exc}")
        _monitor(lanes, deadline, guard, publish)
    except FAILURES as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        for job in lanes:
            try:
                job.finish("" if job.done else error or "interrupted")
            except FAILURES as exc:
                job.error = f"stop: {exc}"
    reports = {job.name: job.receipt(publish) for job in lanes}
    ok = not error and all(r["complete"] for r in reports.values())
    report = {
        "runtime": runtime,
        "status": "complete" if ok else "failed",
        "error": error,
        "lanes": reports,
    }
    try:
        publish("report.json", execute.encode(report))
    except FAILURES as exc:
        print("report.json publish failed", type(exc).__name__, flush=True)
        return False
    return ok
