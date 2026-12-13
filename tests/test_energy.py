"""Energy reconstruction: deterministic fixtures only."""

from pathlib import Path

import numpy as np
import pytest
from numcodecs import Blosc


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_padded_chunks_and_read_only_original(tmp_path):
    import energy_data as ed

    codec = Blosc()
    spec = {
        "zarr_format": 2,
        "filters": None,
        "compressor": codec.get_config(),
        "order": "C",
        "dtype": "<f8",
        "shape": [3, 3],
        "chunks": [2, 2],
    }
    (tmp_path / "a").mkdir()
    with pytest.raises(ValueError, match="original"):
        ed.array(tmp_path, "a", spec)
    data = np.arange(16, dtype="<f8").reshape(4, 4)
    for i, j in np.ndindex(2, 2):
        chunk = data[2 * i : 2 * i + 2, 2 * j : 2 * j + 2].copy()
        (tmp_path / f"a/{i}.{j}").write_bytes(codec.encode(chunk))
    np.testing.assert_array_equal(ed.array(tmp_path, "a", spec), data[:3, :3])
    with pytest.raises(ValueError, match="Unexpected"):
        ed.validate({**spec, "shape": [20000, 20000]})


@pytest.mark.parametrize("sign", [-1, 1])
def test_shifted_elliptical_torus(sign):
    from energy_geometry import Exclude, inventory, mapping

    r = np.linspace(0.3, 1.7, 99)
    z = np.linspace(-1, 1, 121)
    theta = np.linspace(0, 2 * np.pi, 401)
    radius = 0.5
    height = 0.8
    center = 1.0
    phi = ((r - center) / radius) ** 2 + (z[:, None] / height) ** 2
    eq = {
        "major_radius": r,
        "z": z,
        "psi": (0.7 + sign * phi)[:, :, None],
        "magnetic_axis_r": [center],
        "magnetic_axis_z": [0.0],
        "lcfs_r": (center + radius * np.cos(theta))[:, None],
        "lcfs_z": (height * np.sin(theta))[:, None],
    }
    for level in (90, 95, 100):
        for name, side in (("in", -1), ("out", 1)):
            eq[f"rpsi{level}_{name}"] = [center + side * radius * np.sqrt(level / 100)]
    g = mapping(eq, 0)
    volume = 2 * np.pi**2 * center * radius * height
    assert g.polygon_volume() == pytest.approx(volume, rel=1e-4)
    assert g.check_error < 0.001
    # Mean flux in this elliptical cross section is 1/2.
    p = 1000 * (2 - ((r - center) / radius) ** 2)
    result = inventory(g, r, 0.0, p)
    assert result["we_kj"] == pytest.approx(1.5 * 1.5 * volume, rel=0.005)
    assert result["branch_l1_relative"] < 1e-8
    p[r > 1.3] = np.nan
    with pytest.raises(Exclude, match="chord_span"):
        inventory(g, r, 0.0, p)
    eq["rpsi90_in"] = [center]
    with pytest.raises(Exclude, match="surface_check"):
        mapping(eq, 0)


def test_integrated_power_requires_both_clocks_and_all_samples():
    from energy_audit import Exclude, interval

    eq = {
        "time": np.arange(11) * 0.005,
        "whmd": np.linspace(1e4, 3e4, 11),
        "vloop_static": np.ones(11),
        "vloop_dynamic": np.linspace(0, 4, 11),
    }
    s = {
        "time": np.arange(201) * 0.00025,
        "power_nbi": np.full(201, 2e6),
        "power_radiated": np.full(201, 1e5),
        "ip": np.full(201, 5e5),
    }
    terms = interval(eq, s, 0)
    assert terms["nbi_kj"] == pytest.approx(100.0)
    assert terms["static_iv_kj"] == pytest.approx(25.0)
    assert terms["dynamic_iv_kj"] == pytest.approx(50.0)
    assert terms["static_proxy_kj"] == pytest.approx(100.0)
    with pytest.raises(Exclude, match="clock"):
        interval(eq, {**s, "time": s["time"] + 0.00025}, 0)
    eq["vloop_dynamic"][5] = np.nan
    with pytest.raises(Exclude, match="missing_power"):
        interval(eq, s, 0)
