from types import SimpleNamespace

import numpy as np
import pytest

from gyrofluid.node import reduce, run, waves


def wave(k, phase, amp):
    a = np.ones((36, 24, 16))
    a[3, :, 15] += np.sqrt(2 * 36 * 16) * amp * np.cos(2 * np.pi * k * np.arange(24) / 24 + phase)
    return a


def test_kinetic_direction_and_persistence():
    trial = SimpleNamespace(
        req=("00194", "radial", 4, "N", 1000),
        times=[8.0e-6, 10.0e-6],
        trace=np.rec.fromarrays([[8.0e-6, 10.0e-6]], names="time_s"),
        full=[True, True],
        active=[True, True],
        density=[wave(11, 0.0, 0.001), wave(11, 0.5, 0.003)],
    )
    rows, _ = waves.evaluate(
        trial, {4: (8.0e-6, trial.density[0]), 5: (10.0e-6, wave(11, 0.75, 0.004))}
    )
    a = rows[5]
    assert a["amp"] == pytest.approx(0.003) and a["peak"] == 11
    assert (a["peak_x_peak"], a["peak_z_peak"]) == (3, 15)
    assert a["gain_ratio"] == pytest.approx(0.75)
    assert a["persistence"] == pytest.approx(np.cos(0.75))
    assert a["cos"] == pytest.approx(np.cos(0.25))
    assert a["deg"] == pytest.approx(np.degrees(0.25))
    assert a["whole"] == pytest.approx(a["cos"])
    assert waves.checks(a)["passes"] == 1
    assert waves.checks(a | {"cos": a["persistence"]})["phase"] == 0
    assert waves.checks(a | {"full": 0})["passes"] is None
    assert waves.checks(None)["available"] == 0
    trial.times[1] = 11.0e-6
    with pytest.raises(ValueError):
        waves.evaluate(trial, {4: (8.0e-6, trial.density[0]), 5: (10.0e-6, wave(11, 0.75, 0.004))})


def test_unresolved_and_nyquist():
    a = wave(4, 0.0, 0.001)
    a[3, :, 15] += 0.024 * (-1.0) ** np.arange(24)
    info, u = waves.summary(a, 11)
    assert info["share4"] == pytest.approx(0.5)
    assert waves.alignment(u, u) == (None, None, None)
    assert waves.gain(1.0e-13, 0.01) is None and waves.gain(0.2, 0.0) is None
    q, _ = waves.summary(np.ones_like(a), 7)
    assert q["peak"] is None and q["share4"] is None


def test_dominance_thresholds():
    c = {"k4": 1.0e-3, "share4": 0.9, "full": 1}
    n = {"k4": 1.0e-4, "share4": 0.499, "full": 1}
    assert waves.suppression(c, n)["suppressed"] == 1
    assert waves.suppression(c, n | {"share4": 0.5})["suppressed"] == 0
    assert waves.suppression(c | {"share4": 0.88}, n)["suppressed"] is None
    assert waves.suppression(c | {"full": 0}, n)["suppressed"] is None
    assert waves.suppression(c, None)["suppressed"] is None
    assert waves.suppression(c, n | {"full": 0})["ratio"] == pytest.approx(0.1)
    assert waves.suppression(c, n | {"full": 0})["suppressed"] is None


def test_historical_and_kinetic_checks_are_separate():
    start = ("00222", "radial", 6)
    series = {}
    vectors = {}
    for sub in waves.STEPS:
        for scheme in "CNB":
            key = (*start, scheme, sub)
            rows = {}
            v = {}
            for i in [7, 8, 9]:
                rows[i] = {
                    "full": int(scheme == "N"),
                    "time_us": 2 * i,
                    "gain": 2.0,
                    "ref_gain": 1.0,
                    "gain_ratio": 2.0,
                    "cos": 0.70,
                    "persistence": 0.65,
                    "coherence": 0.8,
                    "deg": 0.0,
                    "whole": 0.5,
                    "share": 1.0,
                    "ref_share": 1.0,
                }
                v[i] = np.ones((36, 16))
            series[key] = rows
            vectors[key] = v
    rows, replication = waves.growth(start, series, vectors)
    assert len(rows) == 12 and len(replication) == 6
    assert all(r["passes"] == 1 and r["step_ok"] == 1 for r in rows if r["scheme"] == "N")
    assert all(
        r["replicated"] == 1 and not r["paired_full"] and r["physical_replication"] is None
        for r in replication
    )
    del series[*start, "N", 2000][9]
    rows, _ = waves.growth(start, series, vectors)
    assert all(r["step_ok"] is None for r in rows if r["scheme"] == "N" and r["frame"] == 9)
    assert waves.sensitivity({"gain": 1.11, "full": 1}, {"gain": 1.0, "full": 1})[1] == 0
    assert reduce.unanimous([1, None]) is None
    assert reduce.unanimous([0, 1]) == 0
    with pytest.raises(ValueError):
        reduce.unanimous([])


def test_clean_return_window():
    rows = {
        i: {
            "frame": i,
            "full": int(i < 5),
            "dominated": i in (2, 4, 5),
            "k4": 1e-5 * i,
            "share4": 0.7,
        }
        for i in range(6)
    }
    q = waves.returns(run.PANEL[0], rows)
    assert q["dominant_count"] == 2 and q["first_clean"] == 4 and q["clean_dominant_count"] == 1
    assert q["last_full"] == 4 and q["last_frame"] == 5
