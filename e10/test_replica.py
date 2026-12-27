"""Synthetic and offline tests for the radial crossover replication."""

import hashlib
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from . import channels as prior
from .replica import axisymmetric, raw_metric, windows
from .replica_inputs import FIELDS, Reader, header, verify_cut
from .replica_report import curves, expected, fraction_rows, main, summary
from .surface import geometry
from .surface_check import SHELLS, load_csv

HERE = Path(__file__).resolve().parents[1] / "results/E10/replication"


def test_cohort_and_shared_ages():
    controls = expected()
    assert len(controls) == 116
    fresh = [r for r in controls.values() if r[1] != "pilot"]
    assert len(fresh) == 104 and len({(r[2], r[3]) for r in fresh}) == 27
    assert sum(r[1] == "expansion" for r in fresh) == 92
    a, b = prior.pairs()[0]

    def clock(length):
        frame = np.arange(length)
        return frame, frame * 2e-6, np.where(frame >= 300, "6362e2a19fa5", "75c25360e3de")

    clocks = {a: clock(731), b: clock(520)}
    ends = {a.group: 520}
    spans = {a.kappa: slice(400, 520)}
    times = windows(a, b, clocks, ends, spans)
    assert "overlap" not in times
    assert times["common"] == ((320, 520),) * 2
    assert times["terminal"] == ((531, 731), (320, 520))
    assert times["shared"] == ((400, 520),) * 2
    clocks[a] = clock(660)
    assert windows(a, b, clocks, ends, spans)["overlap"] == ((460, 520),) * 2
    clocks[b][-1][350] = "75c25360e3de"
    with pytest.raises(ValueError, match="Window"):
        windows(a, b, clocks, ends, spans)


def test_minimal_arrays_and_all_cut_cells():
    rng = np.random.default_rng(42)
    data = rng.standard_normal((4, 9, 36, 24, 16), dtype=np.float32)
    stream = io.BytesIO()
    np.save(stream, data, allow_pickle=False)
    raw = stream.getvalue()
    np.testing.assert_array_equal(header(raw, 4), data)
    with pytest.raises(ValueError):
        header(raw[:-1], 4)
    with pytest.raises(ValueError):
        header(raw, 5)
    fields = np.take(data[1:], [1, 8], axis=1)
    cut = np.take(data[..., 8], prior.SITES, axis=2)
    rec = {"ni": cut[:, 1], "moment9": cut}
    c = prior.pairs()[0][0]
    verify_cut(c, rec, 1, fields)
    fields[0, 1, 26, 23, 8] += 1
    with pytest.raises(AssertionError):
        verify_cut(c, rec, 1, fields)


def test_input_requires_whole_object_hash_without_network(monkeypatch):
    reader = object.__new__(Reader)
    data = b"example for chunk reassembly"
    meta = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    pool = SimpleNamespace(map=map)
    monkeypatch.setattr("e10.replica_inputs.CHUNK", 5)
    reader.get = lambda c, k, m, s, e: data[s:e]
    assert reader.receive(None, FIELDS, meta, pool) == data
    reader.get = lambda c, k, m, s, e: b"x" * (e - s)
    with pytest.raises(ValueError, match="SHA-256"):
        reader.receive(None, FIELDS, meta, pool)


def test_geometry_rounding_guard():
    g = {
        "x": np.linspace(0, 0.12, 37),
        "y": np.linspace(0, 0.18426927174562848, 25),
        "z": np.linspace(-np.pi, np.pi, 17),
    }
    g.update({k: np.ones((36, 24, 16), dtype=np.float32) for k in ("jacobgeo", "bmag")})
    g["b_i"] = np.ones((3, 36, 24, 16), dtype=np.float32)
    g["jacobgeo"][14, 6, 1] += np.spacing(np.float32(1.0))
    averaged, size = axisymmetric(g)
    assert size == 1
    geo = geometry(averaged, SHELLS)
    raw = raw_metric(g, geo)
    np.testing.assert_allclose(raw["j"].mean(-1), geo["j"][..., 0], rtol=0, atol=1e-14)
    assert geo["closed"].sum() == 11
    assert g["jacobgeo"][14, 6, 1] > 1
    g["b_i"][0, 18, 8, 7] = 1.01
    with pytest.raises(ValueError, match="axisymmetric"):
        axisymmetric(g)


def test_distinguish_means_individual_signs_and_crossing_position():
    d = np.zeros((4, 34))
    d[:, :11] = np.array([-2.0, -3.0, 1.0, 1.0])[:, None]
    d[:, 11:] = np.array([2.0, -1.0, 2.0, 0.5])[:, None]
    row = summary({"D": d})
    assert row["broad"] == row["exact"] == row["bracket"] == 1
    assert row["both_signs"] == 1 and row["rise_positive"] == 3
    assert row["transitions"] == "12"
    d[:, 11] = -1
    row = summary({"D": d})
    assert row["broad"] == row["bracket"] == 1 and row["exact"] == 0 and row["transitions"] == "13"
    d[:, 12] = -1
    assert summary({"D": d})["bracket"] == 0
    assert summary({"D": d}, np.array([0.01, 0.01, 0.49, 0.49]))["broad"] == 0


def test_normalization_before_pairing_and_incomplete_share():
    x = np.ones((1, 34))
    raw = {
        k + "_" + side: x * a
        for k in ("G", "low", "mid", "measure")
        for side, a in [("nt", 4), ("pt", 2)]
    }
    raw["low_nt"] *= 0.5
    raw["low_pt"] *= 0.75
    np.testing.assert_allclose(curves(raw)["low"], 0.5)
    np.testing.assert_allclose(curves(raw, True)["low"], -0.25)
    tag = {
        "nt": "00000",
        "pt": "00028",
        "panel": "expansion",
        "kappa": 1.1,
        "abs_delta": 0.6,
        "MW": 0.1,
    }
    block = {"00000": {1: tag}}
    assert next(fraction_rows(block, ["00000"], raw))["valid"] == 1
    raw["G_nt"][0, 25] = 0
    (row,) = list(fraction_rows(block, ["00000"], raw))
    assert row["valid"] == 0 and row["difference"] == ""


def test_rebuild_published_replication(tmp_path):
    main(HERE, tmp_path)
    for k in ("means", "tests", "pairs", "shares", "accounting", "locations", "composition"):
        assert (HERE / (k + ".csv")).read_bytes() == (tmp_path / (k + ".csv")).read_bytes()
    checks = load_csv(tmp_path / "tests.csv")
    primary = [
        r for r in checks if r["by"] == "all" and r["cohort"] == "new104" and r["units"] == "rate"
    ]
    assert len(primary) == 9
    for r in primary:
        assert r["broad"] == r["bracket"] == "1"
        if r["window"] == "common":
            assert r["pairs"] == "104" and r["rise_positive"] == "102" and r["both_signs"] == "93"
            assert r["transitions"] == "12" and r["exact"] == "1"
    omit = [
        r
        for r in checks
        if r["by"] == "omit_geometry" and r["cohort"] == "new104" and r["units"] == "rate"
    ]
    assert len(omit) == 27 and all(r["transitions"] == "12" for r in omit)


def test_individual_vs_ensemble_and_composition():
    counts = load_csv(HERE / "locations.csv")
    for n, exact, strong in [("new104", 5, 79), ("pooled116", 6, 87)]:
        (row,) = [r for r in counts if r["cohort"] == n and r["window"] == "common"]
        assert int(row["all_radii"]) == exact
        assert int(row["strong"]) == int(row["strong_both"]) == strong
    for r in load_csv(HERE / "composition.csv"):
        assert float(r["via_total"]) + float(r["via_mix"]) == pytest.approx(float(r["D"]), abs=2e-6)
        if r["cohort"] == "new104" and r["window"] == "common" and r["x"] == "12":
            assert float(r["via_total"]) < 0 < float(r["D"]) < float(r["via_mix"])
