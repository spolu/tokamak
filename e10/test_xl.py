"""Synthetic and aggregate-only checks of the XL transport experiment."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from forecast.data import GRID
from forecast.mixers import Binormal
from forecast.model import AxialT

from e0.physics import EV, MASS

from .check_law import DC, ISO, NET, C, score
from .circuit import trace
from .displacement import measure
from .intervene import redistribute
from .transport import readout, reduce_window
from .xl import directions, projection, temporal_gates


def fixture():
    x, j, z = np.indices(GRID)
    y = (2 * np.pi / 24) * j
    geo = {
        "x": np.linspace(0, 0.12, 37),
        "y": np.linspace(0, 0.18, 25),
        "z": np.linspace(-np.pi, np.pi, 17),
        "b_i": np.stack((0 * y, 0.3 + 0 * y, 1 + 0 * y)),
        "bmag": 1 + 0.04 * np.sin(y) + 0.001 * z,
        "jacobgeo": 2 + 0.2 * np.cos(y),
    }
    fields = np.zeros((9, *GRID))
    n = 1e19 * (2 - x / 35 + 0.24 * np.cos(y))
    fields[0] = fields[1] = n
    fields[3] = 100.0 * n
    fields[5] = n * (100**2 + (140 - x + 7 * np.cos(y)) * EV / MASS["ion"])
    fields[7] = 2 * n * (180 + x - 5 * np.cos(y)) * EV / MASS["ion"]
    fields[8] = -20 * np.sin(y) + z * np.cos(y)
    scale = SimpleNamespace(
        mean=np.zeros(9), std=np.array([1e19] * 2 + [1e23] * 2 + [1e29] * 4 + [100.0])
    )
    return fields, geo, scale


def test_differentiable_readout_and_flux_split():
    raw, g, scale = fixture()
    field = torch.tensor(raw / scale.std[:, None, None, None], requires_grad=True)
    obs = readout(field, scale, g)
    ref = reduce_window(raw[None], g)
    check = measure(raw[None], g)
    for key in ("P", "Q", "X", "iso"):
        assert obs[key].item() == pytest.approx(ref[key][1], rel=1e-10)
    assert check["P"] == pytest.approx(ref["P"][1])
    assert check["gradient"] * check["flux"] == pytest.approx(ref["gradient"][1])
    assert check["P"] + check["Q"] / 3 == pytest.approx(ref["par"][1])
    assert 2 * check["Q"] / 3 - check["P"] == pytest.approx(ref["perp"][1])
    assert ref["par"][1] > 0 > ref["perp"][1]
    grad = torch.autograd.grad(obs["P"], field, retain_graph=True)[0]
    fixed = torch.autograd.grad(obs["P_fixed"], field)[0]
    torch.testing.assert_close(grad[:8], fixed[:8])
    assert not fixed[-1].count_nonzero() and grad[-1].count_nonzero()
    with torch.no_grad():
        for channel in (1, 5, 7, 8):
            eps = torch.zeros_like(field)
            pos = (channel, 12, 2, 8)
            eps[pos] = 1e-6
            fd = (readout(field + eps, scale, g)["P"] - readout(field - eps, scale, g)["P"]) / 2e-6
            assert float(fd) == pytest.approx(float(grad[pos]), abs=1e-6)


def test_thermal_transfer_changes_one_ring_not_total_energy():
    raw, _, scale = fixture()
    z = torch.tensor(raw / scale.std[:, None, None, None]).expand(1, 4, -1, -1, -1, -1)
    y = redistribute(z, scale, 12, 1, 3.0)
    dx = (y - z).numpy()[0] * scale.std[None, :, None, None, None]
    assert np.count_nonzero(dx) == 48
    np.testing.assert_allclose(dx[2, 5, 12, :, 8], -dx[2, 7, 12, :, 8], rtol=1e-12)
    n = raw[1, 12, :, 8]
    np.testing.assert_allclose(dx[2, 5, 12, :, 8] * MASS["ion"] / (EV * n), -2)
    np.testing.assert_allclose(dx[2, 7, 12, :, 8] * MASS["ion"] / (2 * EV * n), 1)
    with pytest.raises(ValueError):
        redistribute(z, scale, 12, 0, 1000)


def test_complex_gate_projection_and_matched_rotations():
    torch.manual_seed(33)
    layer = Binormal(32)
    x = torch.randn(1, 1, 2, 12, 2, 32)
    r = torch.randn_like(x)
    g = torch.autograd.grad((r * layer(x)).sum(), [layer.ends, layer.middle])
    rng = np.random.default_rng(42)
    delta = rng.normal(size=(1, 7, 1, 32, 32)) + 1j * rng.normal(size=(1, 7, 1, 32, 32))
    delta[:, [0, -1]] = delta[:, [0, -1]].real
    probes = np.stack(list(directions(delta)))
    gram = lambda a: a @ a.conj().swapaxes(-2, -1)
    for d in probes:
        np.testing.assert_allclose(gram(d), gram(delta), atol=1e-12)
    answer = projection(g, probes)
    # The map is linear in its real and complex coefficients. Keep one bin at a time.
    with torch.no_grad():
        for k in (0, 2, 6):
            layer.ends.zero_()
            layer.middle.zero_()
            if k in (0, 6):
                layer.ends[k // 6].copy_(torch.tensor(delta[0, k].real))
            else:
                layer.middle[k - 1].copy_(torch.view_as_real(torch.tensor(delta[0, k])))
            assert float((r * layer(x)).sum()) == pytest.approx(answer[0, 0, k], abs=6e-5)


def test_head_gate_minus_one_is_self_only():
    torch.manual_seed(16)
    model = AxialT(grid=(2, 2, 2), history=4, depth=2, heads=3, width=12).eval()
    args = (torch.randn(1, 4, 9, 2, 2, 2), torch.randn(1, 11, 2, 2, 2), torch.randn(1, 3))
    mask = torch.zeros(2, 3, dtype=torch.bool)
    mask[1, 1] = True
    expected = trace(model, *args, replace=mask)[0]
    with temporal_gates(model, -mask.float()):
        torch.testing.assert_close(model(*args), expected)
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def test_target_block_is_never_an_input_to_the_next_block_rule():
    x = np.arange(1, 21, dtype=float)[None]
    r = {key: x.copy() for key in ("P", "Q", "par", "perp", "X", "iso", "signed", "gradient")}
    r["P"] = C * (x - 1)
    assert score(r, 1)["P"]["wave"]["mae"] == pytest.approx(0)
    r["X"][0, -1] = -1e6
    assert score(r, 1)["P"]["wave"]["mae"] == pytest.approx(0)
    assert score(r, 0)["P"]["wave"]["mae"] > 100


def test_frozen_results_and_controls():
    root = Path(__file__).resolve().parents[1] / "results/E10/xl"
    atlas, law, other = (
        json.loads((root / (k + ".json")).read_bytes()) for k in ("atlas", "law", "crosscheck")
    )
    a = atlas["pilot"]
    for route, label, expected in [
        ("wave", "P", C),
        ("dc", "P", DC),
        ("wave", "Q", NET),
        ("wave", "iso", ISO),
    ]:
        assert round(np.median(a[route][label]["slopes"]), 4) == expected
    for group in ("pilot", "validation"):
        b = atlas[group]
        assert np.argmax(b["spectral_rms"][0]) == 0
        assert np.argmax(b["temporal_rms"][0]) == 17 + 8
        assert max(b["rotations"]["fixed_v"]["cosine"]) < b["wave"]["fixed_v"]["cosine"]
        r = law[group]["sites"]["12"]
        for t in ("now", "ahead"):
            assert other[group][t] == pytest.approx(r[t]["P"]["wave"]["normalized_mae"])
    assert r["expected_signs"] == 320 and r["negative_Q"] == 251
    assert max(max(x["relative_rms"]) for x in atlas["interventions"]["finite"].values()) < 0.002
