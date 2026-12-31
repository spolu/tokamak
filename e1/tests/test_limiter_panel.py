"""Frozen limiter roster, coefficient support, admission and single-use worker receipts."""

import json
from collections import Counter

import numpy as np
import pytest

from gyrofluid.limiter import panel, run
from gyrofluid.spatial import cases
from gyrofluid.spatial import panel as spatial


def jobs():
    return [[*key, 2.0e-6] for key in run.expected() if not run.reject(key[0], key[3])]


def test_roster():
    attempts = run.expected()
    admitted = run.roster(jobs())
    assert len(attempts) == len(set(attempts)) == 120
    assert len(admitted) == len({run.name(j) for j in admitted}) == 112
    assert len({run.stem(j) for j in admitted}) == 27
    assert Counter(j[3] for j in admitted) == {
        "cold": 8,
        "native": 12,
        "ends": 20,
        "radial": 20,
        "flat": 10,
        "rule": 10,
        "wet": 12,
        "wend": 10,
        "wrad": 10,
    }
    assert {q for q in attempts if run.reject(q[0], q[3])} == {
        ("00194", ny, 4, "native", order, n)
        for ny in (24, 48)
        for order in (4, 6)
        for n in (1000, 2000)
    }
    assert {q[:3] for q in attempts if q[2]} == {
        ("00194", 24, 4),
        ("00194", 48, 4),
        ("00222", 24, 6),
        ("00222", 48, 5),
        ("00222", 48, 6),
    }
    for _, _, tag, arm, order, n in attempts:
        assert (tag == 0) == (arm == "cold")
        assert order in ((6,) if arm in ("flat", "rule", "wend", "wrad") else (4, 6))
        assert n in ((1000, 2000) if tag else (1000,))


def test_roster_rejects_drift():
    rows = jobs()
    for bad in (rows[:-1], rows[1:] + rows[-1:], [rows[0][:-1], *rows[1:]]):
        with pytest.raises(ValueError):
            run.roster(bad)
    for index, value in [
        (2, False),
        (3, "native"),
        (4, 4.0),
        (5, 2000),
        (6, 1.999e-6),
        (6, np.nan),
    ]:
        rows = jobs()
        rows[0][index] = value
        with pytest.raises(ValueError):
            run.roster(rows)


@pytest.mark.parametrize("ny", [24, 48])
def test_initial_support(ny):
    x = np.random.default_rng(42).normal(size=(9, 36, ny, 16, 8))
    before = x.copy()
    flat = spatial.contrast(x)
    for arm in ("cold", "native", "ends", "radial", "flat", "rule"):
        u = panel.initial(x, arm)
        np.testing.assert_array_equal(x, before)
        np.testing.assert_array_equal(u[..., 0], x[..., 0])
        np.testing.assert_array_equal(u[8], x[8])
        np.testing.assert_allclose(u[1] - u[0], x[1] - x[0], atol=2e-15, rtol=0)
        if arm in ("cold", "native"):
            np.testing.assert_array_equal(u, x)
        elif arm == "ends":
            assert np.count_nonzero(u != x) == 4 * 24 * ny * 2 * 4
            for z in (0, 15):
                assert not u[4:8, 12:, :, z, :][..., [3, 5, 6, 7]].any()
        elif arm == "flat":
            np.testing.assert_array_equal(u, flat)
        else:
            assert np.count_nonzero(u != flat) == 2 * 2 * ny * 16
            slopes = u[:2, :2, ..., 1]
            if arm == "radial":
                np.testing.assert_array_equal(slopes, x[:2, :2, ..., 1])
            else:
                n0, n1, n2 = x[:2, :3, ..., 0].mean(axis=(0, 2))
                expected = np.stack((2 * n1 - n0 - n2, n2 - n1)) / np.sqrt(3)
                delta = slopes - flat[:2, :2, ..., 1]
                np.testing.assert_allclose(
                    delta, np.broadcast_to(expected[:, None], delta.shape), atol=1e-15
                )


def test_prepare(tmp_path, monkeypatch):
    def load(root, sid, ny):
        cold = np.zeros((9, 36, ny, 16, 8))
        cold[:2, ..., 0] = cold[4:8, ..., 0] = 1
        warm = cold.copy()
        warm[4, 12, :, 0, 3] = 2 if sid == "00194" else 0.7
        return ny, {tag: (tag * 2.01e-6, warm if tag else cold) for tag in range(9)}

    monkeypatch.setattr(cases, "load", load)
    # Keep the test small; spatial packet tests cover the binary layout and phi exclusion.
    monkeypatch.setattr(cases, "packet", lambda ny, dg: dg[4, 12, :, 0, 3].tobytes())
    files = panel.prepare(tmp_path)
    rows = run.roster(json.loads(files.pop("input/jobs.json")))
    assert set(files) == {"input/" + run.stem(j) + ".bin" for j in rows}
    for job in rows:
        _, ny, tag, arm, _, _, dt = job
        assert dt == (tag + 1) * 2.01e-6 - tag * 2.01e-6
        packet = np.frombuffer(files["input/" + run.stem(job) + ".bin"], dtype=float)
        np.testing.assert_allclose(
            packet, np.full(ny, 0.7 if arm in ("native", "wet") else 0), atol=1e-15
        )


@pytest.mark.parametrize("flag", ["mean", "gauss", "corner", "bad_faces"])
def test_reject_changed_screen(tmp_path, monkeypatch, flag):
    monkeypatch.setattr(cases, "load", lambda *args: (None, [(0, None), (2e-6, None)]))
    monkeypatch.setattr(cases, "check", lambda x: {"mean": 0, "gauss": 0, flag: 1})
    with pytest.raises(ValueError, match="changed"):
        next(panel.origins(tmp_path))


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OUT", str(tmp_path / "out"))
    (tmp_path / "out").mkdir()
    (tmp_path / "input").mkdir()
    return tmp_path


@pytest.mark.parametrize("marker", ["HOLD", "STOP"])
def test_guard(worker, marker):
    (worker / marker).touch()
    with pytest.raises(RuntimeError, match="Stopped"):
        panel.prepare(worker)
    with pytest.raises(RuntimeError, match="Stopped"):
        run._preflight()


def test_worker_preflight(worker):
    folder = worker / "input"
    (folder / "jobs.json").write_text(json.dumps(jobs()))
    for job in jobs():
        path = folder / (run.stem(job) + ".bin")
        if not path.exists():
            with path.open("xb") as f:
                f.truncate(10708992 if job[1] == 24 else 21325824)
    assert run._preflight() == run.roster(jobs())
    path.write_bytes(b"short")
    with pytest.raises(ValueError, match="size"):
        run._preflight()
    path.unlink()
    with pytest.raises(ValueError, match="packet set"):
        run._preflight()


@pytest.mark.parametrize("status", [0, 3])
def test_worker_receipt(worker, monkeypatch, status):
    job = jobs()[-1 if status else 0]
    folder = worker / "out" / run.name(job)
    initial = worker / "input" / (run.stem(job) + ".bin")
    initial.write_bytes(b"input")
    exe = worker / f"evolve{job[1]}"
    exe.write_bytes(b"solver")
    field = 36 * 16 * job[1] * 8 * 8
    state = 2 * field * job[4]
    outputs = {"origin.f64": field, "trace.csv": 1, "modes.csv": 1}
    outputs.update(
        {"failure.f64": state} if status else {"final.f64": state, "potential.f64": field}
    )

    def solve(cmd, *, cwd, stdout, stderr, check):
        assert cmd == [
            exe,
            initial,
            *map(str, job[4:]),
            "pressure" if job[3] in run.WEIGHTED else "equal",
        ]
        assert cwd == folder and not check and stderr == run.subprocess.STDOUT
        stdout.write(b"solver log\n")
        for key, size in outputs.items():
            with (cwd / key).open("xb") as f:
                f.truncate(size)
        return run.subprocess.CompletedProcess(cmd, status)

    monkeypatch.setattr(run.subprocess, "run", solve)
    assert run.solve(job) == status
    receipt = json.loads((folder / "receipt.json").read_bytes())
    assert receipt["request"] == job and receipt["exit"] == status
    assert receipt["input"] == run.digest(initial) and receipt["binary"] == run.digest(exe)
    assert receipt["outputs"] == {k: run.digest(folder / k) for k in (*outputs, "run.log")}
    with pytest.raises(FileExistsError):
        run.solve(job)
    (folder / "receipt.json").unlink()
    (folder / "origin.f64").write_bytes(b"short")
    with pytest.raises(ValueError, match="size"):
        run._outputs(folder, job, status)
    (folder / "origin.f64").unlink()
    with pytest.raises(ValueError, match="outputs"):
        run._outputs(folder, job, status)
