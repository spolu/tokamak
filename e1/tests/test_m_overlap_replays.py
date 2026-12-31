"""Check pre-merge decoder support and warm feedback windows without GPU inference."""

from importlib import import_module

import numpy as np
import pytest

replays = import_module("results.E5.m-overlap.replays")


def test_site_effects_match_each_pair_and_keep_the_original_reference_scale():
    names = ("m222", "mo-c", "mo-d", "mo-e", "mo-fcn3")
    panels = {m: {} for m in names}
    ids = list(range(16))
    for sid in ids:
        ref = np.ones(6)
        ref[-1] = -17 if sid == 0 else -1  # mean absolute Q_i = 2, even if case 0 drops
        for w in replays.site_errors.WINDOWS:
            for cell in replays.site_errors.SITES:
                for m, shift in zip(names, (0, 3, 1, 6, 9), strict=True):
                    value = ref.copy()
                    value[-1] += shift
                    gap = m == "mo-fcn3" or (m == "mo-e" and sid == 0)
                    panels[m][sid, w, cell] = (ref, None, "density") if gap else (ref, value, "")
    rows = [
        r for _, r in replays.site_contrasts(ids, panels) if r["window"] == "tail" and r["cell"] == 12
    ]
    pairs = {(r["baseline"], r["alternative"]): r for r in rows if "baseline" in r}
    d = pairs["m222", "mo-d"]
    assert d["runs"] == 16 and d["wins"] == 0 and d["baseline_error"] == 0
    assert d["change"] == pytest.approx(1 / 12)
    e = pairs["mo-c", "mo-e"]
    assert e["runs"] == 15 and e["Qi_contribution"] == e["change"] == 0.25
    f = pairs["m222", "mo-fcn3"]
    assert f["runs"] == 0 and f["wins"] is None and f["change"] is None
    assert f["Qi_contribution"] is None
    (interaction,) = [r for r in rows if "interaction" in r]
    assert interaction["runs"] == 15 and interaction["interaction"] == pytest.approx(2 / 12)


def test_overlap_is_rms_of_shared_cells_only_with_native_cold_clock():
    record = {
        "sid": "fixture",
        "cold": {"steps": 601, "failure": ""},
        "windows": {"warm": {"steps": 100, "failure": ""}},
    }
    data = {"frame": np.arange(602)}
    for mode, n in [("cold", 601), ("warm", 100)]:
        x = np.arange(1, n + 1)[:, None, None] + np.arange(32)[None, None, :]
        data[f"overlap_{mode}_rms"] = np.broadcast_to(x, (n, 9, 32))
    fields = list(range(9))
    rows = list(replays.disagreement("mo-c", record, data, fields))
    assert len(rows) == 45
    for row in rows:
        assert {k for k in row if k.startswith("x")} == {
            f"x{j}" for j in range(36) if j not in (0, 11, 12, 35)
        }
        start = {"first": 1, "tail": 502, "age": 400, "warm": 1}[row["window"]]
        n = 1 if row["window"] == "first" else 100
        assert row["complete"] and row["frames"] == n
        for cell, slot in ((1, 0), (10, 9), (13, 10), (34, 31)):
            want = np.sqrt(np.mean((np.arange(start, start + n) + slot) ** 2))
            np.testing.assert_allclose(row[f"x{cell}"], want)
    with pytest.raises(ValueError, match="Codec identity"):
        list(replays.disagreement("mo-d", record, data, fields))
    record["cold"].update(steps=420, failure="stopped")
    data["overlap_cold_rms"] = data["overlap_cold_rms"][:420]
    rows = list(replays.disagreement("mo-e", record, data, fields))
    assert all(r["x1"] is None for r in rows if r["window"] in ("age", "tail"))
    assert {r["frames"] for r in rows if r["window"] == "age"} == {20}
    data["overlap_cold_rms"] = data["overlap_cold_rms"][:, :, :-1]
    with pytest.raises(ValueError, match="Codec coverage"):
        list(replays.disagreement("mo-e", record, data, fields))


def test_warm_first_and_final_50_do_not_mix_or_impute_missing_leads():
    counts = np.zeros((100, 6, 36), dtype=int)
    counts[0, 2, 30] = 4
    counts[49, 2, 35] = 33
    counts[50, 2, 29] = 2
    counts[-1, 2, 35] = 3
    leads = [
        {
            "lead_us": i * 2,
            "mse": [i] * 9,
            "radial_mse": np.full((9, 36), i),
            "correlation": [None] * 9,
            "retained_rms": [0.0] * 9,
        }
        for i in range(1, 101)
    ]
    warm = {
        "steps": 100,
        "failure": "",
        "horizon": {"leads": leads},
        "validity": {"by_lead_and_x": counts},
    }
    record = {"sid": "fixture", "windows": {"warm": warm}}
    first, late, *series = [v for _, v in replays.warm_rows("mo-c", record)]
    assert first["Tpar_e_bad_per_frame"] == first["Tpar_e_bad_outer6_per_frame"] == 4
    assert late["Tpar_e_bad_per_frame"] == 5 / 50
    assert late["Tpar_e_bad_outer6_per_frame"] == 3 / 50
    assert [r["mse"] for r in series] == [1, 4, 32, 50, 100]
    assert series[-1]["phi_retained_rms"] == 0 and series[-1]["phi_correlation"] is None
    warm.update(steps=0, failure="stopped", validity=None, horizon=None)
    first, late, *series = [v for _, v in replays.warm_rows("mo-c", record)]
    assert first["Tpar_e_bad_per_frame"] is None and not late["complete"]
    assert all(r["mse"] is None and r["phi_retained_rms"] is None for r in series)
