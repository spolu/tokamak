import numpy as np
import pytest

from gyrofluid.kinetic import spectrum


def panel():
    return {(run, arm): [] for run in ("00194", "00222") for arm in ("base", "seam", "wall", "y48")}


def wave(k, ny=24):
    a = np.ones((9, 36, ny, 16))
    a[0, :2] += 0.02 * np.cos(2 * np.pi * k * np.arange(ny) / ny)[:, None]
    return a


def lane(k, ny=24):
    zero = np.ones((9, 36, ny, 16))
    signal = wave(k, ny)
    return (
        [(0, 0.0, zero)]
        + [(10000 + step, step * 5e-9, zero) for step in (1, 10, 50, 100)]
        + [(frame, frame * 2.001e-6, signal) for frame in range(1, 9)]
    )


def test_power_normalization_seam_and_blank_shares():
    samples = panel()
    a = wave(22, 48)
    a[0, :2] += 0.01 * (-1.0) ** np.arange(48)[:, None]
    a[1, :, 0] += 1e-11
    a[1, :, -1] -= 1e-11
    samples["00194", "y48"] = [(0, 0.0, a)]
    tables = spectrum.score(samples)
    ne, ni, phi = tables["trace"]
    assert ne["mode"] == 22 and ne["inner_share"] == 1
    assert ne["inner_rms"] ** 2 == pytest.approx(0.02**2 / 2 + 0.01**2)
    assert ne["power_k22"] == pytest.approx(0.02**2 / 2 / 18)
    assert ne["mode_share"] == pytest.approx(2 / 3)
    modes = [r for r in tables["spectrum"] if r["field"] == "ne"]
    assert [r["k"] for r in modes] == list(range(1, 25))
    assert modes[-1]["power"] == pytest.approx(0.01**2 / 18)
    assert sum(r["power"] for r in modes) == pytest.approx(ne["rms"] ** 2)
    assert ni["seam_share"] == 1 and ni["rms"] > 0
    assert ni["inner_share"] == pytest.approx(2 / 36)
    assert phi["rms"] == 0 and phi["mode"] is None
    assert phi["seam_share"] is phi["inner_share"] is phi["mode_share"] is None


def test_native_gate_and_distinct_probe_crossings():
    samples = panel()
    samples["00194", "base"] = lane(11)
    samples["00222", "base"] = lane(7)
    samples["00194", "y48"] = lane(22, 48)
    samples["00222", "y48"] = lane(7, 48)
    samples["00194", "base"][2] = (10010, 51e-9, wave(7))
    samples["00222", "base"][5] = (1, 2.001e-6, np.ones((9, 36, 24, 16)))
    tables = spectrum.score(samples)
    rows = {(r["run"], r["arm"]): r for r in tables["onset"]}
    assert rows.keys() == samples.keys()
    assert all(r["joint_gate"] for r in rows.values())
    assert rows["00194", "base"]["tag"] == 1
    assert rows["00222", "base"]["tag"] == 2
    assert rows["00194", "y48"]["y48_peak"] == "grid-relative"
    assert rows["00222", "y48"]["y48_peak"] == "fixed"
    assert rows["00222", "wall"]["last_tag"] is None
    hits = {
        (r["sampling"], r["region"], r["threshold"]): r
        for r in tables["crossing"]
        if r["run"] == "00194" and r["arm"] == "base" and r["field"] == "ne"
    }
    assert hits["all", "domain", 1e-4]["tag"] == 10010
    assert hits["native", "domain", 1e-4]["us"] == pytest.approx(2.001)
    assert hits["native", "inner", 0.01]["tag"] == 1
    assert hits["native", "domain", 0.01]["tag"] is None


@pytest.mark.parametrize("failure", ["partial", "wrong_mode", "half_inner", "absent"])
def test_no_inference_if_either_base_fails(failure):
    samples = panel()
    samples["00194", "base"] = lane(11)
    samples["00194", "y48"] = lane(22, 48)
    base = lane(7)
    if failure == "partial":
        base.pop()
    elif failure == "wrong_mode":
        base[5] = (1, 2e-6, wave(11))
    elif failure == "half_inner":
        a = wave(7)
        a[0, 2:4] = a[0, :2]
        base[5] = (1, 2e-6, a)
    else:
        base = [(tag, t, base[0][2]) for tag, t, _ in base]
    samples["00222", "base"] = base
    rows = spectrum.score(samples)["onset"]
    assert all(not r["joint_gate"] and r["y48_peak"] is None for r in rows)
    failed = next(r for r in rows if r["run"] == "00222" and r["arm"] == "base")
    assert failed["base_gate"] == (None if failure == "partial" else 0)
    assert failed["tag"] == (None if failure == "absent" else 1)


def test_empty_and_malformed_panel():
    samples = panel()
    tables = spectrum.score(samples)
    assert all(tables.values()) and len(tables["onset"]) == 8
    key = ("00222", "seam")
    for tag, a in [(1, wave(7)), (0, wave(7, 48)), (0, wave(7).astype(np.float32))]:
        samples[key] = [(tag, 0.0, a)]
        with pytest.raises(ValueError):
            spectrum.score(samples)
    del samples[key]
    with pytest.raises(ValueError):
        spectrum.score(samples)
