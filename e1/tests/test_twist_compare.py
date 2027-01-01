from types import SimpleNamespace

import numpy as np
import pytest

from gyrofluid.twist import compare, fields, reference, run


def fake(sid, arm, sub, first=None, missing=False):
    a = np.ones((4, 36, 24, 16))
    if arm != "cold":
        k, f, sign = run.PROBES[sid, arm, 0]
        env = np.ones((4, 36, 1, 16))
        env[1:, :, :, 0] = 6
        env[:, 11:] = 0
        env[1:] *= 20 if k == 4 else 0.75
        y = np.arange(24) + 0.5
        a += (
            (1 if sign == "plus" else -1)
            * env
            * np.sqrt(2)
            * 1.0e-10
            / f
            * np.cos(2 * np.pi * k * y[:, None] / 24)
        )
    times = np.arange(4) * 2.0e-6
    trace = np.rec.fromarrays([sub * np.arange(4), times], names="step,time_s")
    return SimpleNamespace(
        times=list(times),
        trace=trace[: 2 if missing else 4],
        density=a,
        full=np.ones(4, bool),
        req=(sid, arm, 0, "P", sub),
        inner={"first": first},
        parent={"low_step": None},
    )


def mock():
    old, live = {}, {}
    sid = "00194"
    for k in (4, 11):
        for f, sub in compare.SETTINGS:
            for req in compare.keys(sid, "C", k, f, sub):
                a = fake(sid, req[1], sub)
                old[(*req[:3], "B" if req[1] == "cold" else "P", sub)] = a
                for arm in run.ARMS:
                    trial = fake(sid, req[1], sub)
                    trial.times = trial.times[:3]
                    trial.trace = trial.trace[:3]
                    if arm == "R":
                        trial.density = trial.density[..., ::-1]
                    if arm == "O" and k == 4 and req[1] != "cold":
                        trial.density[1:] = 1 + (trial.density[1:] - 1) * 0.025
                    live[(*req[:3], arm, sub)] = trial
    return live, old


def test_ordering_exposure_missing():
    a = fake("00194", "k4_1_plus", 1000, first=1000)
    b = fake("00194", "k4_1_minus", 1000)
    c = fake("00194", "cold", 1000)
    assert compare.response((a, b, c), 1, 4)[1]["eligible"]
    assert not compare.response((a, b, c), 2, 4)[1]["eligible"]
    c = fake("00194", "cold", 1000, missing=True)
    vector, stats = compare.response((a, b, c), 2, 4)
    assert vector is not None and stats["amp"] > 0 and not stats["eligible"]
    assert stats["even_ratio"] is None and not stats["cold_available"]
    assert compare.response((a, c, b), 2, 4)[0] is None


def test_mixed_and_thresholds():
    assert compare.classify([0.1, 0.05, 0.1], True) == "large reduction"
    assert compare.classify([0.5, 2.0, 1.0], True) == "comparable"
    assert compare.classify([10.0, 14.0, 11.0], True) == "large increase"
    assert compare.classify([0.1, 10.0, 11.0], True) == "intermediate/mixed"
    assert compare.classify([None, 0.1, 0.1], True) == "unresolved"
    assert compare.classify([1.0, 1.0, 1.0], False) == "unresolved"
    with pytest.raises(ValueError):
        compare.classify([0.1, 0.2], True)


def test_paired_contrasts_and_failed_control():
    live, old = mock()
    rows, replication, margins = compare.pairs("00194", live, old)
    assert len(rows) == 126 and len(replication) == 12 and len(margins) == 84 * 52
    assert all(r["replicated"] for r in replication)
    out = compare.contrasts("00194", 2, rows)
    assert all(r["switch"] == 1 for r in out["receiver"])
    for r in out["specificity"]:
        assert r["retained"] and r["loss"] == (r["scheme"] == "O")
    for r in out["comparisons"]:
        assert r["result"] == (
            "large reduction" if r["contrast"] == "O/C" and r["k"] == 4 else "comparable"
        )
    live["00194", "k11_2_minus", 0, "C", 1000].density[2] = 1.0
    live["00194", "k4_1_plus", 0, "T", 2000].trace = live["00194", "k4_1_plus", 0, "T", 2000].trace[
        :2
    ]
    rows, _, _ = compare.pairs("00194", live, old)
    assert rows["T", 4, 1, 2000, 2]["gain"] is None
    assert not rows["R", 11, 1, 2000, 2]["control_ok"]
    assert rows["R", 4, 1, 2000, 2]["control_ok"]
    out = compare.contrasts("00194", 2, rows)
    for r in out["comparisons"]:
        assert (r["result"] == "unresolved") == (r["k"] == 11 or "T" in r["contrast"])


@pytest.mark.parametrize("k", [4, 7, 11])
def test_shared_trace_formula(k):
    rng = np.random.default_rng(k)
    a = np.zeros((36, 16, 24, 8))
    # Populate the two independent end planes with one value per shared vertex.
    for z, b in [(0, 0), (-1, 4)]:
        nodes = rng.standard_normal((13, 24))
        a[:12, z, :, b] = nodes[:-1]
        a[:12, z, :, b + 1] = nodes[1:]
    for arm in run.ARMS:
        b = reference.corners(a, arm)
        r = fields.measures(a, b, k, arm)
        assert r["free_jump_V"] == 0 and r["jump_prediction_error_V"] < 1.0e-11
        assert (r["lower_jump_rel"] > 1.0e-8) == (arm in ("C", "T"))
        assert (r["upper_jump_rel"] > 1.0e-8) == (arm == "R")


def test_small_jump_on_large_background():
    # The injected harmonic can be a tiny fraction of the available power.
    rng = np.random.default_rng(7)
    a = np.zeros((36, 16, 24, 8))
    shared = rng.normal(size=(11, 24))
    a[:11, 0, :, 1] = a[1:12, 0, :, 0] = shared
    b = a.copy()
    b[:11, 0, :, 1] = np.nextafter(shared, np.inf)
    r = fields.measures(a, b, 11, "O")
    assert 0 < r["lower_jump_V"] < 1e-13
    assert r["upper_jump_V"] == 0


def test_missing_cold_does_not_invalidate_other_target_comparisons():
    live, old = mock()
    cold = live["00194", "cold", 0, "F", 2000]
    cold.trace = cold.trace[:2]
    rows, _, _ = compare.pairs("00194", live, old)
    q = rows["F", 4, 1, 2000, 2]
    assert q["gain"] > 0 and not q["usable"] and not q["cold_available"]
    assert q["even_ratio"] is None and q["cold_cosine"] is None
    tests = compare.contrasts("00194", 2, rows)
    for r in tests["comparisons"]:
        assert (r["result"] == "unresolved") == ("F" in r["contrast"])
