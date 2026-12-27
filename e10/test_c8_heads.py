"""Synthetic checks, no solver inputs or trained weights."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from forecast.model import AxialT, patchify

from . import c8
from . import c8_heads as hd
from . import c8_kinetic as kn
from . import c8_subspace as sub
from . import c8_transfer as tr
from .xl import temporal_gates


def test_last_query_matches_per_head_gate_and_hooks_restore():
    torch.manual_seed(55)
    model = AxialT(grid=(2, 4, 2), history=8, width=544, heads=17, depth=3).eval()
    args = torch.randn(1, 8, 9, 2, 4, 2), torch.randn(1, 11, 2, 4, 2), torch.randn(1, 3)
    with torch.inference_mode():
        intact, d, single, attention, err = hd.capture(model, args, spatial=True)
        assert d.shape == single.shape == (2, 34, 32)
        assert err < 1e-6 and np.all(attention > 0)
        np.testing.assert_allclose(attention.sum(1), 1)
        for i in [0, 10, 16, 17, 20, 33]:
            gates = torch.zeros(3, 17)
            gates[1 + i // 17, i % 17] = -1
            with temporal_gates(model, gates):
                gated = model(*args)
            with sub.intervene(model, i, torch.from_numpy(d[:, i])):
                edited = model(*args)
            torch.testing.assert_close(gated, edited, atol=1e-6, rtol=1e-5)
            assert not torch.allclose(edited, intact)
        with (
            pytest.raises(RuntimeError, match="test restoration"),
            sub.intervene(model, 1, torch.from_numpy(d[:, 1])),
        ):
            raise RuntimeError("test restoration")
        torch.testing.assert_close(model(*args), intact, rtol=0, atol=0)


def test_lag_zero_is_latest_value():
    model = AxialT(grid=(2, 2, 2), history=8, width=32, heads=1, depth=1)
    attn = model.blocks[0].time
    packed = torch.zeros(1, 8, 96)
    packed[:, -1, 0] = 8
    packed[:, -1, 32] = 8
    packed[:, :, 64:] = 1
    d, lag, _ = hd.decode(attn, packed, torch.ones(1, 8, 32))
    assert lag[0, 0] > 0.999 and np.all(d == 0)


def test_raw_and_central_moments_against_velocity_sums():
    # No density division. Test both species, two velocity scales, nonzero mean and covariance.
    fields = np.zeros((9, *hd.data.GRID))
    raw = np.zeros((4, *hd.data.GRID))
    expected = []
    for i, speed in enumerate((1e6, 1e4)):
        w = np.array([0.3, 0.8, 0.9]) * (1 + i)
        p = np.array([-1.3, 0.6, 2.4]) * (1 + 0.1 * i)
        perp2 = np.array([1.2, 0.3, 3.2])
        n, u = w.sum(), np.average(p, weights=w)
        for offset, term, power in [(0, np.ones(3), 0), (2, p, 1), (4, p**2, 2), (6, perp2, 2)]:
            fields[i + offset] = w @ term * 1e19 * speed**power
        raw[2 * i] = w @ p**3 * speed**3 / 1e11
        raw[2 * i + 1] = w @ (p * perp2) * speed**3 / 1e11
        expected.extend([n**2 * (w @ (p - u) ** 3), n**2 * (w @ ((p - u) * perp2))])
    actual = kn.kinetic(fields, raw)
    np.testing.assert_allclose(actual[:4, 0, 0, 0], expected, rtol=1e-12)
    fields[:2] = 0
    assert np.isfinite(kn.kinetic(fields, raw)).all()


def test_demeaning_patch_order_and_no_future_feature():
    rng = np.random.default_rng(998)
    a = rng.normal(size=(9, *hd.data.GRID))
    np.testing.assert_array_equal(
        kn.patch(a), patchify(torch.from_numpy(a)).numpy().reshape(hd.PATCHES, -1)
    )
    x = kn.center(kn.patch(a)).reshape(*hd.GRID, -1)
    np.testing.assert_allclose(x.mean(1), 0, atol=1e-14)
    r = {
        "states": np.stack([a.copy(), a.copy()]),
        "standardized": np.repeat(a[None], 8, axis=0),
        "delta": np.zeros((hd.PATCHES, 34, 32)),
        "spatial": np.zeros((hd.PATCHES, 34, 32)),
        "target": a.copy(),
        "m3": a[:4].copy(),
    }
    before, first = kn.design(r)
    r["target"] *= 2
    r["states"][-1] += 5
    r["m3"] *= -1
    after, second = kn.design(r)
    np.testing.assert_array_equal(before, after)
    assert not np.array_equal(first, second)
    np.testing.assert_array_equal(first[:, 64:-72], second[:, 64:-72])
    np.testing.assert_array_equal(tr.NEXT, kn.Y[-72:])


def test_standardized_ridge_agrees_with_direct_solution_and_fold_guard():
    rng = np.random.default_rng(22)
    x = rng.normal(size=(240, 13)) * np.geomspace(1e-3, 1e3, 13)
    y = rng.normal(size=(240, 16))
    a = np.c_[x, y]
    gram = a.T @ a
    u, v = np.arange(13), np.arange(13, 29)
    b = kn.ridge(gram, u, v)
    scale = np.sqrt(np.mean(x**2, axis=0))
    fit = np.linalg.lstsq(
        np.vstack([x / scale, np.sqrt(kn.RIDGE * len(x)) * np.eye(13)]),
        np.vstack([y, np.zeros((13, 16))]),
        rcond=None,
    )[0]
    np.testing.assert_allclose(x @ b, x / scale @ fit, atol=1e-12)
    ref = np.square(y - x @ b).sum(0).reshape(2, 8).sum(1)
    np.testing.assert_allclose(kn.errors(gram, u, v, b), ref)
    with pytest.raises(ValueError, match="non-pilot"):
        kn.select({hd.KINETIC[0]: gram})


def test_erasure_removes_only_conditional_term_in_fixed_probe():
    rng = np.random.default_rng(815)
    w = rng.normal(size=(544, 32)) * np.geomspace(0.1, 2, 32)
    r = rng.normal(size=(32, 8))
    edits = sub.maps(w, r)
    x, d, expected = rng.normal(size=(20, 10)), rng.normal(size=(20, 32)), rng.normal(size=(10, 32))
    moved = sub.displacement(d, x, {"expected": expected}, edits)
    np.testing.assert_allclose((d - moved[0]) @ r, x @ expected @ r, atol=1e-10)
    for m in moved[1:]:
        np.testing.assert_allclose((d - m) @ r, d @ r, atol=1e-10)
        np.testing.assert_allclose(
            np.linalg.norm(m @ w.T, axis=1), np.linalg.norm(moved[0] @ w.T, axis=1)
        )
    with pytest.raises(ValueError, match="Rank-deficient"):
        sub.maps(w, np.zeros_like(r))


def test_public_summary():
    folder = Path(__file__).resolve().parents[1] / "results/E10/c8/heads"
    summary = json.loads((folder / "summary.json").read_bytes())
    assert summary["checkpoint"] == c8.CHECKPOINT
    assert summary["selected"]["head"] == "B3.H04" and summary["selected"]["label"] == "ion_C3perp"
    assert summary["validation_runs"] == 16 and summary["kinetic_runs"] == 4
    assert summary["max_attention_error"] < 5e-5 and summary["max_replay_rms"] < 5e-5
    assert summary["max_norm_mismatch"] < 1e-5

    def table(name):
        with (folder / f"{name}.csv").open() as f:
            return list(csv.DictReader(f))

    heads = table("heads")
    assert tuple(row["head"] for row in heads) == hd.NAMES
    assert sum(int(row["above"]) for row in heads) == 536
    for row in heads:
        assert sum(float(row[f"lag_{lag}us"]) for lag in range(0, 16, 2)) == pytest.approx(1)
    screen = table("readouts")
    assert len(screen) == len(hd.NAMES) * len(kn.LABELS)
    pick = max(
        (r for r in screen if r["pilot_cv_median"]), key=lambda r: float(r["pilot_cv_median"])
    )
    for key in ("label", "head"):
        assert pick[key] == summary["selected"][key]
    assert len(table("decoding")) == 4 * len(kn.LABELS)
    assert len(table("directions")) == 2 * 3 * 10
    transferred = table("transfer")
    assert len(transferred) == 18
    assert {r["candidate"] for r in transferred if r["candidate"]} == {
        hd.NAMES[h] for h, _ in tr.CANDIDATES
    }
