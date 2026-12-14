import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from e0 import floor as f
from e0 import moment9
from e0 import review as audit
from e0.fetch import atomic
from e0.manifest import PILOT, PIN, admission, digest
from e0.physics import CORE, EV, MASS, UNITS
from e0.train32 import authorize


def toy(i):
    rng = np.random.default_rng(i)
    x = rng.normal(size=(100, 3, 24))
    x = np.concatenate([x, x])
    dx = x.copy()
    dx[100:] += i
    data = {
        "Te": 20 + dx,
        "Ti": 30 + x,
        "phi": x,
        "ne": (12 + x) * 1e18,
        "ni": (12 + x) * 1e18,
        "velocity": np.stack((x, x * 0.2, x * 0.1), axis=-1),
        "dy_m": 0.01,
        "weight": np.ones((3, 24)) / 24,
        "x_m": np.array([0.017, 0.04, 0.087]),
        "frame": np.arange(200),
        "cell_count": 200 + i,
        "forecast_cells": 192 + i,
        "forecast_origins": 192 + i,
        "total": np.zeros(9),
        "squares": np.full(9, (200 + i) * 4.0),
        "forecast_delta_squared": np.full(9, (192 + i) * 4.0 * i),
        "forecast_top10_squared": np.full(9, 10 * 4.0 * i),
        "flagged_delta_squared": np.zeros(9),
        "flagged_cells": 0,
        "nonpositive": np.zeros(6, dtype=int),
        "reference_revision": "6362e2a19fa5",
        "time_s": np.arange(200) * 2e-6,
    }
    data.update(
        {
            "m9_" + k: data[k]
            for k in (
                "cell_count",
                "forecast_cells",
                "forecast_origins",
                "total",
                "squares",
                "forecast_delta_squared",
                "forecast_top10_squared",
                "flagged_delta_squared",
                "flagged_cells",
                "nonpositive",
            )
        }
    )
    data.update(
        moment9_fields=moment9.FIELDS,
        moment9_identity=np.zeros(4),
        exb_x=5 + x,
        grad_b_x=np.zeros((3, 24)),
    )
    state = np.empty((200, 9, 3, 24))
    state[:, 8] = x
    for j, (tag, sign) in enumerate([("e", 1), ("i", -1)]):
        data["Tpar" + tag] = data["T" + tag] + x
        data["Tperp" + tag] = data["T" + tag] - x / 2
        gamma = (sign * x + 5) * 1e19
        data["Gamma" + tag] = gamma
        data["thermal" + tag] = 1.5 * EV * data["T" + tag] * gamma
        mass = MASS[moment9.SPECIES[j]]
        n = data["n" + tag]
        u = sign * 100 * x
        data["u" + tag] = u
        state[:, j] = n
        state[:, j + 2] = n * u
        state[:, j + 4] = n * (EV / mass * data["Tpar" + tag] + u**2)
        state[:, j + 6] = n * (2 * EV / mass * data["Tperp" + tag])
    data["moment9"] = state
    return data


def test_moment_support():
    row = toy(1)
    view = f.moment_run(row)
    for k in ["Te", "Ti", "Tpare", "Tperpi", "ue", "ui"]:
        assert_allclose(view[k], row[k])
    assert_allclose(view["Gammae"], row["ne"] * row["exb_x"])
    row["moment9"][0, 0, 1, 1] = 0
    invalid = f.moment_run(row)
    assert invalid["plane_counts"][0] == 1 and "Te" not in invalid
    row["m9_forecast_origins"] = 1
    with pytest.raises(ValueError, match="Unmatched"):
        f.moment_run(row)


def test_influence():
    data = toy(1)
    data["flagged_cells"] = 5
    data["flagged_delta_squared"][4] = 20
    data["Tpare"][0, 1, 1] = -2
    checks = f.influence(data)
    assert checks["plane_nonpositive"]["Tpar_e"] == 1
    assert_allclose(checks["top10_share"], 10 / 193)
    assert_allclose(checks["flagged_share"][4], 5 / 193)
    assert f.influence(toy(0))["top10_share"] == [None] * 9
    data["forecast_top10_squared"][0] = 10000
    with pytest.raises(ValueError, match="decomposition"):
        f.influence(data)


def test_covariance_sign_and_offsets():
    temp = np.array([[4.0, 7.0], [5.0, 8.0]])
    gamma = np.array([[-1.0, 2.0], [3.0, -4.0]]) * 1e19
    weight = np.array([0.25, 0.75])
    w = np.tile(weight, 2) / 2
    ref = np.cov(temp.ravel(), gamma.ravel(), aweights=w, ddof=0)[0, 1] * 1.5 * EV
    assert_allclose(f.conductive(temp + 100, gamma + 1e19, weight), ref)
    assert_allclose(f.conductive(temp, -gamma, weight), -ref)
    assert f.distance(-5.0, 5.0) == 10


@pytest.mark.parametrize("shape,axis", [((100, 24, 3), 0), ((99, 25, 3), 1), ((100, 24, 3), 1)])
def test_power(shape, axis):
    v = np.random.default_rng(42).normal(size=shape)
    power = f.spectrum(v, axis)
    assert len(power) == shape[axis] // 2
    assert_allclose(power.sum(), np.var(v, axis=axis).sum(axis=-1).mean())


def test_time_space_and_quality():
    assert f.crossing([1.0, 0.75, 0.25], 2) == 3
    assert f.crossing([1.0, 0.75, 0.51], 2) is None
    assert f.scales(np.zeros((100, 24)), 0.1) == (None, None)
    x = np.arange(100)
    q = f.block_check(x)
    assert q["drift_flag"] and q["under_sampled"] and q["block_se"] is None
    t = np.arange(100)[:, None]
    y = np.arange(24)
    tau, length = f.scales(np.cos(np.pi * t / 6 + np.pi * y / 6), 0.01)
    assert_allclose([tau, length], [4.0, 0.02])


def synthetic_summary(folder, sid, i):
    sub = folder / "summary"
    sub.mkdir(parents=True)
    data = toy(i)
    frames = data["frame"].tolist()
    times = data["time_s"].tolist()
    revisions = [data["reference_revision"]] * len(frames)
    idx = {"frame": frames, "time_s": times, "revision": revisions}
    kinetic = {k: v[::5] for k, v in idx.items()}
    row = admission(sid)
    marker = {"id": sid, "manifest_sha256": PIN, "bytes": row["listed_bytes"], "sha256": "d" * 64}
    catalog = {
        "source": row,
        "capture": marker,
        "time_s": {"field": dict(zip(frames, times, strict=True))},
        "frame_revision": dict(zip(frames, revisions, strict=True)),
        "layouts": {"field": {"cells": [36, 24, 16]}},
    }
    atomic(sub / "catalog.json", catalog)
    exports = {}
    sizes = {}
    for key, index in [
        ("core", {**idx, "fields": CORE, "units": UNITS}),
        ("extended", {**idx, "missing": [], "time_series": {"field_energy": {"latest_gaps": []}}}),
        ("kinetic", kinetic),
    ]:
        path = sub / f"{key}-index.json"
        atomic(path, index)
        size = path.stat().st_size
        files = {name: {"bytes": 42, "sha256": "e" * 64} for name in audit.PAYLOAD[key]}
        if key == "extended":
            files["series/field_energy.npz"] = {"bytes": 100, "sha256": "d" * 64}
        files["index.json"] = {"bytes": size, "sha256": digest(path)}
        sizes[key] = sum(x["bytes"] for x in files.values())
        exports[key] = {"bytes": sizes[key], "files": files}
    residuals = {
        f"{s}_{k}:{j}": [[x, 1e-14, 2] for x in kinetic["frame"]]
        for s in ("elc", "ion")
        for k in ("M0", "M1", "M2par", "M2perp", "BiMaxwellianMoments")
        for j in range(4 if k == "BiMaxwellianMoments" else 1)
    }
    atomic(
        sub / "reconstruction.json",
        {"missing_comparisons": [], "frame_error_rms_reference_rms": residuals},
    )
    clocks = {
        "incomplete_core": [],
        "noncoincident_kinetic": [],
        "revision_start_frames": {revisions[0]: 0},
        "core": {"count": 200, "missing": [], "step": 1},
        "kinetic": {"count": 40, "missing": [], "step": 5},
    }
    report = {
        "id": sid,
        "capture": marker,
        "clocks": clocks,
        "exports": exports,
        "catalog_sha256": digest(sub / "catalog.json"),
        "reconstruction_sha256": digest(sub / "reconstruction.json"),
        "elapsed_s": {},
        "roundtrip_relative_p50_p90_max": {},
    }
    atomic(sub / "report.json", report)
    h = digest(sub / "report.json")
    data.update(
        forecast_origins=192,
        m9_forecast_origins=192,
        check_names=list("abcdef"),
        check_rmse_rms_max=np.ones((6, 3)),
    )
    np.savez(sub / "reference.npz", id=sid, manifest=PIN, report_hash=h, **data)
    atomic(
        folder / "checked.json",
        {
            "report_sha256": h,
            "reference_sha256": digest(sub / "reference.npz"),
            "sizes": sizes,
            "revision": "a" * 40,
        },
    )
    return sub / "reference.npz"


def test_full_review_before_increment(tmp_path):
    folders = [tmp_path / s for s in PILOT]
    refs = [synthetic_summary(folders[i], sid, i) for i, sid in enumerate(PILOT)]
    scores = f.floor(refs)
    js, md, out = [tmp_path / n for n in ("scores.json", "table.md", "review.json")]
    atomic(js, scores)
    md.write_text(f.table(scores))
    evidence = audit.review(folders, js, md)
    assert evidence["pilot"]["00192"]["transport_check"] < 1e-12
    assert evidence["pilot"]["00192"]["moment9_transport_check"] < 1e-12
    assert evidence["pilot"]["00192"]["moment9_vs_native_rms"]["Te"][0] < 1e-10
    assert evidence["pilot"]["00192"]["moment9_vs_native_windows"]["edge"]["A"]["Gammae"] > 0
    atomic(out, evidence)
    assert authorize("00037", out, digest(out))["id"] == "00037"
    md.write_text("not the computed table")
    with pytest.raises(ValueError, match="reproducible"):
        audit.review(folders, js, md)
    refs[-1].write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum mismatch"):
        audit.audit_export(folders[-1])


def test_train8_reference(tmp_path):
    paths = []
    for i, sid in enumerate(PILOT):
        path = tmp_path / (sid + ".npz")
        paths.append(path)
        np.savez(path, id=sid, manifest=PIN, report_hash="f" * 64, **toy(i))
    result = f.floor(paths)
    json.dumps(result, allow_nan=False)
    assert "Not the validation scorecard" in f.table(result)
    assert "3.5 / 6.3" in f.table(result)
    assert "Signed fluxes" in f.table(result)
    assert "Density fluctuation" in f.table(result)
    assert "Energy · y · low" in f.table(result)
    assert "Next-frame loss" in f.table(result)
    assert "moment9 · forecast state" in f.table(result)
    assert result["moment9"]["persistence"]["fields"] == moment9.FIELDS
    assert_allclose(result["moment9"]["persistence"]["mse"], 3.5)
    assert_allclose(result["moment9"]["summary"]["edge"]["Te"]["median_p90"], [3.5, 6.3])
    assert "Sensitivity to individual cells" in f.table(result)
    assert_allclose(result["persistence"]["mse"], 3.5)
    assert_allclose(result["persistence"]["next_frame_loss"], 3.5)
    assert_allclose(result["persistence"]["std"], 2.0)
    for loc in ("edge", "separatrix", "SOL"):
        q = result["summary"][loc]
        assert_allclose(q["Te"]["median_p90"], [3.5, 6.3])
        for k in ("Te_pdf", "Ti", "ne", "ni", "Qe", "Qi", "E_y", "E_t", "ne_extreme"):
            assert_allclose(q[k]["median_p90"], 0, atol=1e-12)
        raw = result["runs"][PILOT[0]][loc]
        assert raw["A"]["Qe"] > 0 and raw["A"]["Qi"] < 0
        assert abs(raw["quality_A"]["Qe"]["thermal_residual"]) < 1e-11
    bad = toy(1)
    bad["moment9"][5, 1, 1, 1] = 0
    np.savez(paths[1], id=PILOT[1], manifest=PIN, report_hash="f" * 64, **bad)
    marked = f.floor(paths)
    assert marked["moment9"]["invalid_midplane_density"] == [PILOT[1]]
    assert "summary" not in marked["moment9"]
    assert marked["moment9"]["persistence"]["influence"][PILOT[1]]["plane_nonpositive"]["ni"] == 1
    assert "A vs B inconclusive" in f.table(marked)
    with pytest.raises(ValueError, match="Duplicate"):
        f.floor(paths[:-1] + [paths[0]])
    np.savez(paths[0], id="00008", manifest=PIN, report_hash="f" * 64, **toy(0))
    with pytest.raises(ValueError, match="admitted"):
        f.floor(paths)
