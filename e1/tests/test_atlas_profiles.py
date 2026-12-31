"""Synthetic native moments; no simulation or private data required."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from e0.physics import EV, MASS

from forecast import e5_panel
from forecast.data import GRID
from gyrofluid.atlas import profiles


def sample(high):
    """Two populations with known parallel flow, temperature and signed drift."""
    geometry = {
        "x": np.linspace(0, 0.12, 37),
        "y": np.arange(25),
        "z": (np.arange(17) - 8) / 100,
        "b_i": np.zeros((3, *GRID)),
        "bmag": np.ones(GRID),
        "jacobgeo": np.ones(GRID),
    }
    geometry["b_i"][1] = 1
    geometry["jacobgeo"][:, 0] = 2
    fields = np.full((1, 9, *GRID), np.nan)
    f = fields[0, :, 1:35, :, 8]
    for i, species in enumerate(("elc", "ion")):
        scale = EV / MASS[species]
        temp = 5 - high if i else 1 + high
        n = (2 if i else 1 + 2 * high) * 1e18
        f[i] = n
        f[2 + i] = n * np.sqrt(scale)
        f[4 + i] = n * scale * (1 + temp)
        f[6 + i] = n * scale * 2 * temp
    f[8] = 0
    for k in (7, 9):
        offset = geometry["z"][k] * geometry["jacobgeo"][1:35, :, k]
        geometry["bmag"][1:35, :, k] += offset
        fields[0, 8, 1:35, :, k] = offset * (100 - 200 * high)
    return fields, geometry


def expected(p):
    # grad B term = 1. Gamma_e = -306 or 99; Gamma_i = -192 or 210 (10¹⁸ SI).
    cov = p * (1 - p)
    q = cov * 1.5 * EV * 1e18 / 1e3
    return [1 + 2 * p, 1 + p, 5 - p, -4 * cov, -405 * q, 402 * q]


def test_single_frame_signed_transport_and_trapezoid_weights():
    fields, geometry = sample(np.arange(24) == 0)
    result = profiles.reduce(fields, geometry)
    assert result["bad"] == [0] * 34
    # First y: Jacobian 2, endpoint weight 1/2. Total weight = 23.5.
    np.testing.assert_allclose(np.array(result["profile"]).T, [expected(1 / 23.5)] * 34)


def test_center_over_time_not_per_frame():
    a, geometry = sample(0)
    b, _ = sample(1)
    frames = np.concatenate([a[:, :, 1:2], b[:, :, 1:2]])
    window = np.repeat(frames, [25, 75], axis=0)
    fields = np.broadcast_to(window, (100, 9, *GRID))
    result = profiles.reduce(fields, geometry)
    np.testing.assert_allclose(np.array(result["profile"]).T, [expected(0.75)] * 34)
    window[-1, 1, 0, 0, 8] = 0
    assert profiles.reduce(fields, geometry) == {"bad": [1] * 34, "profile": [[None] * 34] * 6}


def test_whole_radius_exclusion_and_no_temperature_floor():
    fields, geometry = sample(0)
    fields[0, :2, 1, 4, 8] = 0
    fields[0, 1, 34, 7, 8] = -1
    fields[0, 6, 12, :, 8] *= -2
    result = profiles.reduce(fields, geometry)
    assert result["bad"] == [2] + [0] * 32 + [1]
    assert all(row[0] is row[-1] is None for row in result["profile"])
    assert result["profile"][1][11] == pytest.approx(-1)
    np.testing.assert_allclose([row[1] for row in result["profile"]], expected(0), atol=1e-14)


def test_reject_partial_windows_wrong_channels_and_missing_stencil():
    fields, geometry = sample(0)
    for invalid in (np.repeat(fields, 2, axis=0), fields[:, :8]):
        with pytest.raises(ValueError):
            profiles.reduce(invalid, geometry)
    fields[0, 8, 12, 0, 7] = np.nan
    with pytest.raises(ValueError, match="stencil"):
        profiles.reduce(fields, geometry)


def test_archive_pin_roster_and_terminal_window(monkeypatch):
    cases = e5_panel.training()
    keys = [m["key"] for m in profiles.METRICS]
    assert keys == ["ne", "Te", "Ti", "exb_turb", "Qe", "Qi"]
    header = "run,kappa,delta,power_MW,window,first_us,last_us,cell,x_cm,ne_bad,ni_bad,"
    rows = [header + ",".join(keys), "ignored,,,,A"]
    for c in cases:
        for i, x in enumerate(profiles.X, 1):
            rows.append(f"{c.sid},{c.kappa},{c.delta},{c.power},B,100,298,{i},{x},0,0,1,2,3,-4,5,6")
    raw = "\n".join(rows).encode()
    monkeypatch.setattr(Path, "read_bytes", lambda self: raw)
    with pytest.raises(ValueError, match="shaping table"):
        profiles.archive(Path.cwd())
    monkeypatch.setattr(profiles, "PROFILES", hashlib.sha256(raw).hexdigest())
    panel = profiles.archive(Path.cwd())
    assert len(panel) == 220 and [r["id"] for r in panel] == [c.sid for c in cases]
    assert panel[0]["profile"] == [[v] * 34 for v in (1, 2, 3, -4, 5, 6)]
    monkeypatch.setattr(e5_panel, "training", lambda: cases[::-1])
    with pytest.raises(ValueError, match="training case"):
        profiles.archive(Path.cwd())
