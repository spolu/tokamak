import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from e0 import floor, moment9, reference
from e0.fetch import atomic
from e0.manifest import PIN, digest
from e0.physics import CORE, EV, MASS, UNITS, drift


def example(nt=13, shape=(2, 3, 4)):
    rng = np.random.default_rng(42)
    dims = (nt, *shape)
    core = rng.normal(size=(nt, 9, *shape)).astype("f4")
    core[:, :2] = 1e18 * (10 + core[:, :2])
    core[:, 2:4] *= 1e5
    core[:, 4:8] += 30
    channels = {}
    for j, s in enumerate(("elc", "ion")):
        n = core[:, j].astype("f8")
        u = core[:, j + 2].astype("f8")
        channels[s + "_M0"] = (n, "m^-3")
        channels[s + "_M1"] = (n * u, "m^-2 s^-1")
        par = n * (EV / MASS[s] * core[:, j + 4].astype("f8") + u * u)
        perp = n * (2 * EV / MASS[s] * core[:, j + 6].astype("f8"))
        for k, v in [("M2perp", perp), ("M2", par + perp), ("M2par", par)]:
            channels[s + "_" + k] = (v, "m^-1 s^-2")
    channels["unused"] = (np.zeros(dims), "V")
    names = list(reversed(channels))
    ext = np.stack([channels[k][0] for k in names], axis=1).astype("f4")
    idx = {
        "frame": list(range(nt)),
        "time_s": [j * 2e-6 for j in range(nt)],
        "revision": ["6362e2a19fa5"] * nt,
    }
    a = {**idx, "fields": CORE, "units": UNITS}
    b = {**idx, "fields_component_units": [[k, 0, channels[k][1]] for k in names], "missing": []}
    return core, ext, a, b


def test_native_channels_and_persistence():
    core, ext, a, b = example()
    view = moment9.Moment9(core, ext, a, b)
    assert moment9.FIELDS == (
        "elc_M0",
        "ion_M0",
        "elc_M1",
        "ion_M1",
        "elc_M2par",
        "ion_M2par",
        "elc_M2perp",
        "ion_M2perp",
        "phi",
    )
    raw = view[:]
    assert_array_equal(raw[:, 8], core[:, 8])
    assert_array_equal(raw[:, :2], core[:, :2])
    assert_allclose(raw[:, 2:4], core[:, :2] * core[:, 2:4], rtol=2e-7)
    assert np.max(view.checks()) < 1e-7
    assert_array_equal(view.cut(slice(-4, None), [1, 0], 2), raw[-4:, ..., 2][:, :, [1, 0]])
    # The forecast state must not depend on the stored flow and temperature ratios.
    core[:, 2:8] = np.nan
    assert_array_equal(view[:], raw)
    ext[9, view.indices[0], 0, 0, 0] = 0
    ext[10, view.indices[4], 0, 0, 1] = -1
    ext[11, view.indices[7], 0, 0, 2] = -1
    x = view[:].astype("f8")
    for batch in (1, 4, 13):
        r = reference.moments_for_persistence(view, a["frame"], batch=batch)
        assert_array_equal(r["nonpositive"], [1, 0, 1, 0, 0, 1])
        assert r["flagged_cells"] == 6
        assert_allclose(
            r["forecast_delta_squared"], (np.diff(x[7:], axis=0) ** 2).sum(axis=(0, 2, 3, 4))
        )


def test_refuse_missing_moments():
    core, ext, a, b = example()
    for change in (
        {"frame": list(range(1, 14))},
        {"revision": ["75c25360e3de"] * 13},
        {"time_s": [0] * 13},
        {"missing": [["ion_M2par", 3]]},
    ):
        with pytest.raises(ValueError):
            moment9.Moment9(core, ext, a, {**b, **change})
    b["fields_component_units"][-1][2] = "wrong"
    with pytest.raises(ValueError, match="ambiguous"):
        moment9.Moment9(core, ext, a, b)


def test_moment_reference_roundtrip(tmp_path):
    shape = (36, 24, 4)
    core, ext, a, b = example(200, shape)
    x, y, z = np.linspace(0, 0.12, 37), np.linspace(-0.09, 0.09, 25), np.linspace(-np.pi, np.pi, 5)
    bmag = np.broadcast_to(np.linspace(1.0, 1.1, 4), shape)
    cov = np.ones((3, *shape))
    jac = np.ones(shape)
    gij = np.zeros((6, *shape))
    gij[0] = gij[3] = gij[5] = 1
    obs = drift(core.astype("f8"), cov, bmag, jac, y[1] - y[0], z[1] - z[0])
    ext = np.concatenate([ext, np.stack(list(obs.values()), axis=1).astype("f4")], axis=1)
    b["fields_component_units"].extend([[k, 0, ""] for k in obs])
    root = tmp_path / "00192"
    exports = {}
    for key, index, data in [("core", a, core), ("extended", b, ext)]:
        d = root / key
        d.mkdir(parents=True)
        atomic(d / "index.json", index)
        np.save(d / "fields.npy", data)
        if key == "core":
            np.savez(d / "geometry.npz", x=x, y=y, z=z, b_i=cov, bmag=bmag, jacobgeo=jac, gij=gij)
        exports[key] = {"files": {f.name: {"sha256": digest(f)} for f in d.iterdir()}}
    atomic(
        root / "report.json",
        {"id": root.name, "capture": {"manifest_sha256": PIN, "id": root.name}, "exports": exports},
    )
    path = tmp_path / "cut.npz"
    reference.prepare(root, path)
    assert path.stat().st_size < 5_000_000
    _, row = floor.load(path)
    m = floor.moment_run(row)
    for k in ["Te", "Ti", "ue", "ui", "Tpare", "Tperpi", "Gammae", "Gammai", "thermale", "thermali"]:
        # Pooled RMS: M2par/M0 minus squared flow cancels, and signed flux crosses zero.
        assert np.linalg.norm(m[k] - row[k]) < 1e-6 * np.linalg.norm(row[k]), k
    assert_allclose(m["forecast_delta_squared"][[0, 1, 8]], row["forecast_delta_squared"][[0, 1, 8]])
    assert m["forecast_origins"] == 192
