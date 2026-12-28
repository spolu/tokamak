"""X2 scheduling, clock and eligibility tests. No native solver or cloud operations."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from e10 import c8_x2 as x
from e10 import c8_x2_run as run


def test_full_clock_and_stops():
    t = np.arange(17) * 2e-6
    logs = ["TWIN frame 505 0 0 0 0 0"]
    for i in range(1, 17):
        step = t[i] - t[i - 1]
        logs.append(f"TWIN step {i} {t[i]} 0.000003 {step} {step}")
        logs.append(f"TWIN frame {505 + i} {t[i]} {i} {3 * i} 0 0")
    assert x.events(logs, t, 17)[-1]["caps"] == 16
    assert x.events(logs[:1], t, 1)[0]["steps"] == 0
    for extra, count in ((logs[:-1], 17), (logs[1:], 17), (logs, 1), (logs + logs[-2:], 17)):
        with pytest.raises(ValueError):
            x.events(extra, t, count)


def test_device_overlap(monkeypatch):
    devices = list("abcdefgh")
    assigned = x.placement(devices)
    assert [assigned[k] for k in x.SECOND] == devices[:4]
    first = {k: {"pid": i + 10, "device": assigned[k]} for i, k in enumerate(x.FIRST)}
    pids = {k: i + 30 for i, k in enumerate(x.SECOND)}
    gpu = [f"{v}, {assigned[k]}" for k, v in pids.items()]
    active = [f"{first[k]['pid']}, {assigned[k]}" for k in x.FIRST[4:]]
    monkeypatch.setattr(x.subprocess, "check_output", lambda *a, **kw: "\n".join(gpu + active))
    seen = x.resident(x.SECOND, pids, assigned, first)
    assert set(seen) == set(x.SECOND)
    active.pop()
    x.resident(x.SECOND, pids, assigned, first)
    active.append("12, c")
    with pytest.raises(ValueError):
        x.resident(x.SECOND, pids, assigned, first)
    with pytest.raises(ValueError):
        x.placement(devices[:4])


@pytest.mark.parametrize("bad", [False, True])
def test_preflight_then_overlap(monkeypatch, tmp_path, bad):
    calls = []
    started = threading.Event()
    fake = SimpleNamespace(send=lambda _: None)

    def save(name, checks):
        assert name == "gate.json" and tuple(checks) == x.KEYS
        assert all(not timed for key, timed in calls)
        calls.append(("receipt", False))

    fake.save = save
    monkeypatch.setattr(x, "selection", lambda *a: {})
    monkeypatch.setattr(x, "verify_refs", lambda *a: None)

    def resident(wave, pids, assigned, peers):
        assert len(pids) == len(wave)
        return {key: {"pid": pids[key], "device": assigned[key]} for key in wave}

    monkeypatch.setattr(x, "resident", resident)

    def inspect(base, key, tag, ref, controls):
        if bad and key == x.KEYS[-1] and tag == "check":
            raise ValueError("Injected preflight failure")
        return {"metrics": {}}

    monkeypatch.setattr(run.audit, "start", inspect)

    def fake_branch(binary, folder, key, timed, files, ref, device, pub, gate, guard, note):
        if timed:
            assert ("receipt", False) in calls
        calls.append((key, timed))
        gate(key, 100 + x.KEYS.index(key))
        if timed and key in x.FIRST[4:]:
            assert started.wait(5)
        if timed and key in x.SECOND:
            started.set()
        return [{"steps": 0, "rhs": 0}] + ([{"steps": 1}] * 16 if timed else [])

    monkeypatch.setattr(run, "branch", fake_branch)
    refs = dict.fromkeys(("nt", "pt"))
    args = (
        None,
        tmp_path,
        {"data": refs},
        refs,
        list("abcdefgh"),
        fake,
        lambda: None,
        lambda *a: None,
    )
    if bad:
        with pytest.raises((threading.BrokenBarrierError, ValueError)):
            run.panel(*args)
        assert not any(timed for _, timed in calls)
    else:
        results, proof = run.panel(*args)
        assert tuple(results) == x.KEYS and len(calls) == 25
        assert proof["check"] == proof["live"]
        assert len(x.outputs()) == 435


def test_unchanged_control_gate():
    f = np.zeros((9, 36, 24, 16, 8))
    f[..., 0] = 1.0
    f[8, ..., 0] = np.random.default_rng(16).standard_normal((36, 24, 16))
    f[8, :, :, 0] = f[8, :, :, -1]
    ref = {
        "side": "nt",
        "d0": f[..., 0] / np.sqrt(8),
        "d1": f[..., 0] / np.sqrt(8),
        "step": [0.1, 0.2],
        "projection": np.broadcast_to(np.eye(96), (12, 96, 96)),
        "factor": np.ones((36, 24, 16)),
    }
    src = np.ones((2, 3, 36, 24, 16, 8))
    controls = []
    assert x.initialize("nt-a0", f, src, ref, controls)["d0"]["other"] == 0
    with pytest.raises(ValueError, match="source"):
        x.initialize("nt-a1", f, src * 1.1, ref, controls)
    f[7, ..., 0] *= 1.05
    with pytest.raises(ValueError, match="Unchanged start"):
        x.initialize("nt-a1", f, src, ref, controls)
