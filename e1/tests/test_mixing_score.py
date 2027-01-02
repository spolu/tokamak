"""Synthetic tests for incomplete contrasts and separate signed power accounts."""

import numpy as np
import pytest

from gyrofluid.buffer import probes
from gyrofluid.mixing import decisions, power, reference, run
from gyrofluid.projected import score


def rows():
    out = []
    states = {}
    for arm in run.ARMS:
        for sub in score.STEPS:
            r = {
                "scheme": arm,
                "sub": sub,
                "replicated": 1 if arm in "NP" else None,
                "full": 1,
                "active": 1,
                "touched": 0,
                "closed": 1,
                "resolved": 1,
                "gain_ratio": 1.2,
                "mean_gain": 150.0,
                "mean_cos": 0.93,
                "mean_hold_cos": 0.92,
                "peak_x": 0,
                "joint_move": 0.11,
            }
            r.update({k + "_rel": 0.8 if arm in "XM" else 1.0 for k in score.SELECT})
            for k in ("even", "odd"):
                r[k + "_native_facing"] = 0.95
                r[k + "_facing"] = 0.94 if arm in "XM" else 0.5
            states[arm, sub] = np.ones((36, 16, 8), complex)
            out.append(r)
    return out, states


def test_two_step_decision():
    r, a = rows()
    comp, verdict = decisions.paired(r, a)
    assert len(comp) == 4
    assert [v["primary"] for v in verdict] == [None, None, 1, 1]
    for row in r:
        if row["scheme"] == "X" and row["sub"] == 1000:
            row["mean_cos"] = 0.92
            row["joint_rel"] = 0.91
    _, v = decisions.paired(r, a)
    assert v[2]["wave"] == v[2]["primary"] == 0 and v[2]["material"] == 1
    r[-1]["active"] = 0
    _, v = decisions.paired(r, a)
    assert v[2]["primary"] == 0 and v[3]["primary"] is None
    r[0]["replicated"] = 0
    assert all(v["primary"] is None for v in decisions.paired(r, a)[1])
    del a["N", 1000]
    assert all(v["wave"] is None for v in decisions.paired(r[1:], a)[1])
    with pytest.raises(ValueError):
        decisions.paired(r, a)


def test_k4_guard():
    data = [
        {
            "scheme": s,
            "sub": t,
            "factor": f,
            "eligible": 1,
            "old_eligible": 1,
            "old_ratio": 1.0,
            "old_cos": 0.99999,
            "primary_ratio": 0.97,
            "primary_cos": 0.999,
            "p_ratio": 1.0,
        }
        for s in run.ARMS
        for f, t in probes.SETTINGS
    ]
    for r in data:
        if r["scheme"] == "M":
            r["p_ratio"] = 12.0
    assert [v["class_vs_P"] for v in decisions.judge(data)] == ["comparable"] * 3 + [
        "large increase"
    ]
    data[-1]["eligible"] = 0
    assert list(decisions.judge(data))[-1]["class_vs_P"] == "unresolved"
    data[3]["old_ratio"] = 1.02
    assert not any(v["paired"] for v in decisions.judge(data))
    with pytest.raises(ValueError):
        list(decisions.judge(data[:-1]))


def test_path_identities():
    rng = np.random.default_rng(56)
    geo = rng.uniform(0.25, 2.0, (2, 16, 8, 20))
    k0 = rng.normal(size=(2, 16, 8))

    def book(arm):
        data = rng.normal(size=reference.FACES) + 1j * rng.normal(size=reference.FACES)
        data[..., 4] = (
            data[..., 0] - data[..., 2]
            if arm == "X"
            else data[..., 3]
            if arm == "M"
            else data[..., 0]
        )
        poly = rng.normal(size=(11, 2, 16, 8, 60)).astype(complex)
        poly[..., 13] = np.stack([reference.lift(geo, c[..., 4]) for c in data])
        poly[..., 59] = poly[..., :59].sum(-1)
        return k0 + poly[1:, ..., 59].sum(0), (poly, None, data)

    base, b = book("P")
    for arm in "XM":
        end, a = book(arm)
        tables = {"paths": []}
        power.paths({"scheme": arm}, geo, base, end, b, a, k0, tables)
        for mode in ("joint", "pair", "slope", "weighted"):
            terms = {
                r["term"]: complex(r["real"], r["imag"])
                for r in tables["paths"]
                if r["mode"] == mode
            }
            assert terms["total"] == pytest.approx(1.0)
            for key in ("P", "arm"):
                assert terms["direct_at_" + key] + terms["face_response_from_" + key] + terms[
                    "other_change"
                ] == pytest.approx(1.0)


def test_corrupt_jump_and_power():
    geo = np.ones((2, 16, 8, 20))
    poly = np.zeros((11, 2, 16, 8, 60), complex)
    data = np.zeros(reference.FACES, complex)
    act = np.zeros(reference.ACTIONS)
    rates = np.zeros(reference.POWERS)
    reference.check("X", geo, poly, data, act, rates)
    data[1, 0, 1, 2] = 0.02j
    with pytest.raises(AssertionError):
        reference.check("X", geo, poly, data, act, rates)
    data[1, 0, 1, 2] = 0
    rates[2, 13] = rates[2, 59] = 1.0
    with pytest.raises(AssertionError):
        reference.check("X", geo, poly, data, act, rates)


def test_stage_vs_midpoint():
    # A skew cross term cancels at every stage even though pairing a finite
    # change with the bin's endpoint sum can produce a nonzero allocation.
    a, b = 1.0, 2.0
    da, db = -b, a
    assert 2 * a * da + 2 * b * db == 0
    assert (2 * a + da) * da + (2 * b + db) * db != 0
    assert power.components([4, 1, 2, 9, 2])["product"] == 1
