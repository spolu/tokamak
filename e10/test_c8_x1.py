"""E10-C8-X1: bounds, gates, temporal and source controls, no simulator or private data."""

import numpy as np
import pytest

from e10 import c8_x1 as x
from e10 import c8_x1_run as run


def test_clock_stops_at_one_target():
    t = np.array([0.0, 2e-6])
    start = "TWIN frame 505 0 0 0 0 0"
    step = "TWIN step 1 2e-6 2e-6 2e-6 2e-6"
    end = "TWIN frame 506 2e-6 1 3 0 0"
    assert run.verify_clock([start], t, 1)[0]["steps"] == 0
    assert run.verify_clock([start, step, end], t, 2)[1]["rhs"] == 3
    for lines, count in (
        ([start, step], 1),
        ([start, end], 2),
        ([start, step, end, step], 2),
        ([start, step, end, end], 2),
    ):
        with pytest.raises(ValueError):
            run.verify_clock(lines, t, count)
    assert len(run.outputs()) == 51
    assert not any("507" in path for path in run.outputs())


@pytest.mark.parametrize("failure", [False, True])
def test_preflight_barrier(tmp_path, monkeypatch, failure):
    events = []

    class Store:
        def save(self, name, data):
            assert name == "gate.json" and tuple(data) == x.KEYS
            events.append("receipt")

        def send(self, path):
            raise AssertionError(path)

    def fake(binary, dest, key, timed, *args):
        events.append((key, timed))
        if failure and key == x.KEYS[-1] and not timed:
            raise ValueError("outside tolerance")
        return [{"steps": 0}]

    monkeypatch.setattr(run, "branch", fake)
    monkeypatch.setattr(run, "selection", lambda *args: {})
    refs = dict.fromkeys(x.SID)
    plan = {"arms": list(x.KEYS), "solver": run.twins.REVISION, "data": refs}
    args = (None, tmp_path, plan, refs, Store(), lambda: None, lambda *args: None)
    preflight = [(k, False) for k in x.KEYS]
    if failure:
        with pytest.raises(ValueError, match="outside tolerance"):
            run.panel(*args)
        assert events == preflight
    else:
        assert tuple(run.panel(*args)) == x.KEYS
        assert events == preflight + ["receipt"] + [(k, True) for k in x.KEYS]


def test_initialization_and_fail_closed():
    rng = np.random.default_rng(815)
    f = np.ones((9, 36, 24, 16, 8))
    f[..., 1:] = 0
    f[6:8, ..., 0] = 1 + np.arange(36)[:, None, None]
    f[8, ..., 0] = rng.standard_normal((36, 24, 16))
    f[8, :, :, 0] = f[8, :, :, -1]
    a = f[..., 0] / np.sqrt(8)
    ref = {
        "side": "nt",
        "factor": np.ones((36, 24, 16)),
        "step": np.array([0.01, 0.01]),
        "projection": np.broadcast_to(np.eye(96), (12, 96, 96)),
        "d0": a.copy(),
        "d1": a.copy(),
    }
    f[6, ..., 0] *= 1.05
    ref["expected_ep"] = f[:8, ..., 0] / np.sqrt(8)
    src = np.ones((2, 3, 36, 24, 16, 8))
    assert x.gate("nt-ep", f, src, ref, src)["face"] < 1e-12
    with pytest.raises(ValueError, match="source"):
        x.gate("nt-ep", f, src * 1.1, ref, src)
    for channel in (0, 1, 6, 7, 8):
        other = f.copy()
        other[channel, ..., 0] *= 1.001
        with pytest.raises(ValueError, match="outside tolerance"):
            x.gate("nt-ep", other, src, ref, src)
    f[8, :12, :, 0, 0] = np.roll(f[8, :12, :, 0, 0], 12, 1)
    with pytest.raises(ValueError, match="parallel connection"):
        x.gate("nt-ep", f, src, ref, src)
