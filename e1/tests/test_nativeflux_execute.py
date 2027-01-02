"""Synthetic clocks, links and subprocesses. No GPU or solver invocation."""

import json
from types import SimpleNamespace

import pytest

from gyrofluid.kinetic import execute as startup
from gyrofluid.kinetic import panel
from gyrofluid.nativeflux import execute

ROWS = [
    ("0", "GPU-" + "a" * 36, "NVIDIA H100 80GB HBM3", "9.0", "81559", "80000", "580.1"),
    ("1", "GPU-" + "b" * 36, "NVIDIA H100 PCIe", "9.0", "81559", "80000", "580.1"),
]
TAGS = [0, 10001, 10010, 10050, 10100, 1, 2, 3, 4, 5]


def terminal():
    lines = ["COLD base 1 36 24 16 12 8 -0.6 1000000 0 13 .003", "Starting main loop ..."]
    t = 0.0
    dt = 1.97e-8
    for step in range(1, 509):
        t += dt
        lines.append(f"STEP {step} {t:.17g} {dt:.17g} {dt:.17g} {1 + int(t / 2e-6)}")
    lines.extend(
        [
            f"COLD_END {step} {t:.17g} 6",
            f"Number of update calls {step}",
            f"Number of forward-Euler calls {3 * step + 2}",
        ]
    )
    return "\n".join(lines) + "\n"


def test_parse():
    text = terminal()
    clock = execute.parse(text)
    assert clock.complete() and clock.frame == 5 and clock.steps == clock.calls == 508
    assert clock.rhs == 1526
    assert [tag for tag, _ in clock.samples] == TAGS
    assert 10e-6 <= clock.samples[-1][1] == clock.now < 10.02e-6
    for bad in (
        text.replace("base 1", "base 0"),
        text.replace("-0.6", "0.6"),
        text.replace("STEP 100 ", "STEP 101 "),
        text.replace("COLD_END", "STEP 509 0 0 0 6\nCOLD_END"),
        text.replace("COLD_END 508", "COLD_END 507"),
        text.replace(" 6\nNumber", " 9\nNumber"),
        text.replace("update calls 508", "update calls 507"),
        text.replace("1526", "1523"),
        text.split("COLD_END")[0],
        text.split("Number")[0],
    ):
        with pytest.raises(ValueError):
            execute.parse(bad)


def test_devices():
    assert execute.devices(ROWS) == [r[1] for r in ROWS]
    for wrong in (ROWS[:1], ROWS + ROWS, ROWS[::-1]):
        with pytest.raises(ValueError):
            execute.devices(wrong)
    for index, value in enumerate(("0", ROWS[0][1], "H200", "8.0", "94000", "75999", "569.1")):
        row = list(ROWS[1])
        row[index] = value
        with pytest.raises(ValueError):
            execute.devices([ROWS[0], row])


def test_preflight(monkeypatch, tmp_path):
    kit = tmp_path / "kit"
    lib = kit / "base/libg0gyrokinetic.so"
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b"base")
    (kit / "pilot").write_bytes(b"new pilot")
    base = startup.digest(b"base")
    monkeypatch.setitem(panel.PINS, "base/libg0gyrokinetic.so", base)
    monkeypatch.setattr(
        execute.shutil, "disk_usage", lambda _: SimpleNamespace(free=50_000_000_000)
    )
    occupied = []
    monkeypatch.setattr(startup, "smi", lambda q, _: ROWS if q == "gpu" else occupied)
    links = "\n".join(
        f"{path.split('/')[-1]} => {kit / path} (0x0)"
        for path in (
            "base/libg0gyrokinetic.so",
            "cuda/lib/libcudss.so.0",
            "cuda/lib/libcublas.so.12",
            "cuda/lib/libcublasLt.so.12",
            "deps/blas/lib/libopenblas.so.0",
            "deps/blas/lib/liblapacke.so.3",
        )
    )

    def ldd(cmd, **kwargs):
        assert cmd == ["ldd", "-r", kit / "pilot"]
        assert kwargs["env"]["LD_LIBRARY_PATH"].split(":")[0] == str(kit / "base")
        return links

    monkeypatch.setattr(execute.subprocess, "check_output", ldd)
    assert execute.preflight(kit, tmp_path) == {
        "gpus": ROWS,
        "libraries": {"base": links},
        "sha256": {"pilot": startup.digest(b"new pilot"), "base/libg0gyrokinetic.so": base},
    }
    links = links.replace("/base/", "/seam/")
    with pytest.raises(ValueError, match="wrong dynamic library"):
        execute.preflight(kit, tmp_path)
    occupied.append(("101", ROWS[0][1]))
    with pytest.raises(ValueError, match="occupied"):
        execute.preflight(kit, tmp_path)
    lib.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="base library changed"):
        execute.preflight(kit, tmp_path)


@pytest.fixture
def pair(tmp_path, monkeypatch):
    state = SimpleNamespace(
        processes=[],
        timers=[],
        logs=[terminal(), terminal()],
        files={},
        rows=[],
        running=False,
        unavailable=None,
    )

    class Process:
        def __init__(self, cmd, *, cwd, stdout, env, **kwargs):
            i = len(state.processes)
            self.pid = 101 + i
            self.returncode = None
            self.cmd = cmd
            self.cwd = cwd
            self.env = env
            state.processes.append(self)
            state.rows.append((str(self.pid), ROWS[i][1]))
            stdout.write(state.logs[i].encode())

        def poll(self):
            if self.returncode is None and not state.running:
                self.returncode = 0
            return self.returncode

        def kill(self):
            self.returncode = -9

        def wait(self, timeout):
            self.waited = True
            return self.returncode

    class Timer:
        def __init__(self, interval, callback):
            assert 0 < interval <= 600
            self.callback = callback

        def start(self):
            state.timers.append(self)

        def cancel(self):
            self.cancelled = True

    def bundle(folder, tag, ny):
        assert ny == 24
        return f"{folder.name}/{tag}".encode()

    def publish(name, raw):
        if name == state.unavailable:
            raise OSError("storage failure")
        assert name not in state.files
        state.files[name] = raw

    def run(guard=lambda: None):
        ok = execute.run(
            tmp_path / "kit", tmp_path / "scratch", execute.time.time() + 600, guard, publish
        )
        assert all(p.waited and p.returncode is not None for p in state.processes)
        assert all(t.cancelled for t in state.timers)
        report = json.loads(state.files["report.json"])
        assert report["status"] == ("complete" if ok else "failed")
        return ok, report["lanes"]

    monkeypatch.setattr(execute, "preflight", lambda *_: {"gpus": ROWS})
    monkeypatch.setattr(execute.subprocess, "Popen", Process)
    monkeypatch.setattr(execute.threading, "Timer", Timer)
    monkeypatch.setattr(startup, "smi", lambda *_: state.rows)
    monkeypatch.setattr(startup, "bundle", bundle)
    state.run = run
    return state


def test_run(pair, tmp_path):
    ok, lanes = pair.run()
    assert ok and len(pair.files) == 24
    for i, role in enumerate(("stock", "observed")):
        proc = pair.processes[i]
        assert proc.cmd == [tmp_path / "kit/pilot", *panel.command("00194", "base")]
        assert proc.cwd == tmp_path / "scratch" / role
        assert proc.env == {
            **startup.environment(proc.cwd, tmp_path / "kit", "base", ROWS[i][1]),
            "OMP_NUM_THREADS": "8",
            "TCV_TRACE": str(i),
        }
        lane = lanes[role]
        assert lane["resident"] and lane["complete"] and lane["elapsed_s"] >= 0
        text = pair.files[f"{role}/solver.log"].decode()
        assert text == terminal() and lane["steps"] == 508
        assert [(r["tag"], r["time_s"]) for r in lane["samples"]] == execute.parse(text).samples
        for tag in TAGS:
            assert pair.files[f"{role}/{tag:05}.tar"] == f"{role}/{tag}".encode()


def test_live_probe_waits_for_next_step(pair, monkeypatch):
    text = terminal()
    prefix = text[: text.index("STEP 2 ") + 4]
    pair.logs = [prefix, prefix]
    pair.running = True

    def resume(seconds):
        assert pair.running and 0 < seconds <= 2
        for process in pair.processes:
            role = process.cwd.name
            assert f"{role}/00000.tar" in pair.files and f"{role}/10001.tar" not in pair.files
            with (process.cwd / "solver.log").open("a") as f:
                f.write(text[len(prefix) :])
        pair.running = False

    monkeypatch.setattr(execute.time, "sleep", resume)
    ok, _ = pair.run()
    assert ok and len(pair.files) == 24


def test_run_independent_failure(pair):
    pair.logs[0] = "COLD corrupt\n"
    ok, lanes = pair.run()
    assert not ok and lanes["stock"]["error"] and lanes["observed"]["complete"]
    assert pair.files["stock/solver.log"] == b"COLD corrupt\n"
    assert "observed/00005.tar" in pair.files


@pytest.mark.parametrize("missing", ["stock/00004.tar", "stock/solver.log"])
def test_run_publish_failure(pair, missing):
    pair.unavailable = missing
    ok, lanes = pair.run()
    assert not ok and lanes["observed"]["complete"]
    assert "storage failure" in lanes["stock"]["error"]
    assert pair.files["observed/solver.log"] == terminal().encode()


def test_run_requires_residence(pair):
    def guard():
        if len(pair.processes) == 2:
            pair.rows.pop()

    ok, lanes = pair.run(guard)
    assert not ok and lanes["stock"]["complete"] and not lanes["observed"]["resident"]


@pytest.mark.parametrize("failure", ["guard", "deadline", "wrong_gpu"])
def test_run_abort(pair, failure):
    pair.running = True
    pair.logs = ["starting\n", "starting\n"]

    def guard():
        if len(pair.processes) == 2:
            if failure == "guard":
                raise RuntimeError("lease revoked")
            if failure == "deadline":
                for timer in pair.timers:
                    timer.callback()
            if failure == "wrong_gpu":
                pair.rows[0] = ("101", ROWS[1][1])

    ok, lanes = pair.run(guard)
    assert not ok
    for role in ("stock", "observed"):
        assert lanes[role]["exit"] == -9 and lanes[role]["error"]
        assert pair.files[role + "/solver.log"] == b"starting\n"
