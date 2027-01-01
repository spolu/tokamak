"""Paired signs, clean exposures and complete endpoint requirements."""

from types import SimpleNamespace

import numpy as np
import pytest

from gyrofluid.buffer import probes, run


def fake_lanes():
    lanes = {}
    for req in run.PANEL:
        sid, arm, _, method, sub = req
        if arm == "radial":
            continue
        sizes = 4
        t = np.zeros(sizes, dtype=[("step", int), ("time_s", float)])
        t["step"] = np.arange(sizes) * sub
        t["time_s"] = np.arange(sizes) * 2e-6
        f = np.ones((sizes, 36, 24, 16))
        if method == "P":
            k, level, side = run.PROBES[req[:3]]
            cos = np.cos(k * np.arange(24) * np.pi / 12)
            advantage = (k == 4) == (sid == "00194")
            gain = np.array([1.0, 2.0, 4.0, 8.0]) if advantage else np.array([1.0, 2.0, 2.0, 2.0])
            f[:, 0:11] += (
                cos[:, None]
                * gain[:, None, None, None]
                * 1e-10
                / level
                * (1 if side == "plus" else -1)
            )
        lanes[req] = SimpleNamespace(
            req=req,
            times=list(t["time_s"]),
            trace=t,
            density=f,
            full=[True] * sizes,
            inner={"first": None},
            parent={"low_step": None},
        )
    return lanes


def test_sign_controls():
    rows = probes.collect(fake_lanes())
    assert len(rows["responses"]) == 48
    assert [r["verdict"] for r in rows["decisions"] if r["primary"]] == ["k4", "target"]
    assert all(r["pass_response"] for r in rows["responses"])
    for r in rows["responses"]:
        assert r["x01"] == pytest.approx(2 / 11, abs=1e-7)
        assert r["ends"] == pytest.approx(2 / 16, abs=1e-7)
        assert r["share"] == pytest.approx(1.0, abs=1.0e-9)


def test_declined_step_and_missing_endpoint():
    lanes = fake_lanes()
    c = lanes["00194", "cold", 0, "B", 1000]
    c.inner["first"] = 3000
    assert probes.available(c, 3)
    c.parent["low_step"] = 2999
    assert not probes.available(c, 3)
    early = lanes["00222", "k4_1_plus", 0, "P", 2000]
    early.trace = early.trace[:3]
    assert probes.available(early, 3) is None
    r = probes.collect(lanes)
    assert all(x["verdict"] == "unresolved" for x in r["decisions"] if x["primary"])
    assert all(x["eligible"] for x in r["decisions"] if not x["primary"])
    assert sum(not v["available"] for v in r["responses"]) == 1


def test_even_zonal_and_shift():
    wave = np.broadcast_to(np.cos(np.arange(24)[:, None] * np.pi / 3), (36, 24, 16))
    base = np.ones_like(wave)
    x, v = probes.response(base + wave + 0.25, base - wave + 0.25, base, 4)
    assert v["even_ratio"] == pytest.approx(0.25 * np.sqrt(2))
    assert probes.overlap(x, -x) == pytest.approx((-1, 1))
    assert probes.overlap(x, x * 1.0e-15) == (None, None)


@pytest.mark.parametrize(
    ("ratios", "decision"),
    [
        ([2, 3, 4], "k4"),
        ([0.5, 0.4, 0.25], "target"),
        ([0.75, 1, 1.99], "similar"),
        ([1.99, 2, 2], "unresolved"),
        ([2, None, 2], "unresolved"),
    ],
)
def test_thresholds(ratios, decision):
    assert probes.judge(ratios, True) == decision
    assert probes.judge(ratios, False) == "unresolved"
