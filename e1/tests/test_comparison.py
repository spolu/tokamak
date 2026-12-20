import csv
import json
import math
import re
from pathlib import Path

import pytest
import torch

from forecast.big import SIZES
from forecast.comparison import JOBS, MIXERS, REFERENCE, build
from forecast.exports import PIN
from forecast.mixers import (
    CLOSED,
    PATCH_GRID,
    Binormal,
    Fourier,
    ParallelAttention,
    modes,
    phases,
    shift_periods,
    translate,
)
from forecast.model import AxialT
from forecast.panels import SCALE_PIN


@pytest.fixture(scope="module", autouse=True)
def threads():
    n = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(n)


def test_e2_handoff_matches_full_validation_selections():
    results = Path(__file__).resolve().parents[2] / "results"
    panel = json.loads((results / "E2/checkpoints.json").read_bytes())
    assert panel["split_sha256"] == PIN and panel["scales_sha256"] == SCALE_PIN
    assert (panel["history"], panel["support_history"]) == (4, 32)
    assert (panel["horizon"], panel["batch"], panel["seed"]) == (1, 4, 17)
    entries = panel["checkpoints"]
    assert entries[panel["reference"]]["job"] == "xl"
    assert entries[panel["alternative"]]["job"] == "l"
    assert (
        entries[panel["reference"]]["targets"]
        == entries[panel["alternative"]]["targets"]
        == 1_000_000
    )
    e1 = json.loads((results / "E1/reference.json").read_bytes())
    assert entries["axial-m-200k"].items() >= e1["checkpoint"].items()

    # Axial-T XL has no final selection. FAFT XL is a separate job in both larger budgets.
    groups = {
        200_000: ("E2", (set(JOBS) - {"xl"}) | {"reference"}),
        400_000: ("E2d/double", set(SIZES)),
        1_000_000: ("E2d/big", set(SIZES)),
    }
    assert len(entries) == len({v["key"] for v in entries.values()}) == 14
    for targets, (folder, jobs) in groups.items():
        with (results / folder / "losses.csv").open() as f:
            full = [r for r in csv.DictReader(f) if r["scope"] == "full"]
        selected = {v["job"]: v for v in entries.values() if v["targets"] == targets}
        assert selected.keys() == jobs
        for job, ckpt in selected.items():
            best = min(
                (r for r in full if r["job"] == job),
                key=lambda r: (float(r["valid_loss"]), int(r["step"])),
            )
            assert int(best["examples"]) == targets == panel["batch"] * ckpt["step"]
            assert int(best["step"]) == ckpt["step"]
            assert int(best["parameters"]) == ckpt["parameters"]
            assert ckpt["key"].endswith(f"/recover/{ckpt['step']:05d}.pt")
            assert re.fullmatch("[0-9a-f]{64}", ckpt["sha256"])


def test_frozen_sizes_and_schedule():
    plan = REFERENCE.schedule()
    assert (
        REFERENCE.history,
        REFERENCE.support_history,
        plan.horizon,
        plan.batch,
        plan.updates,
    ) == (4, 32, 1, 4, 50000)
    assert plan.initialization == "scratch" and plan.seed == 17
    counts = {}
    for key in JOBS:
        with torch.device("meta"):
            model = build(key)
        counts[key] = sum(p.numel() for p in model.parameters())
        assert model.variant == key
        assert model.encoder.out_features // model.blocks[0].time.heads == 32
    assert counts == {
        "small": 924648,
        "large": 9963272,
        "xl": 28635688,
        "local": 3618696,
        "fno": 3578760,
        "afno": 3609480,
        "faft": 3615240,
        "faft-zero": 3615240,
    }
    with pytest.raises(ValueError):
        build("reference")
    with pytest.raises(ValueError):
        build("small", history=8)


@pytest.mark.parametrize("name", MIXERS)
def test_only_spatial_path_changes_and_all_weights_receive_gradients(name):
    torch.manual_seed(17)
    ref = AxialT(history=4)
    torch.manual_seed(17)
    model = build(name)
    assert torch.equal(model.decoder.weight, ref.decoder.weight)
    for a, b in zip(model.blocks, ref.blocks, strict=True):
        assert torch.equal(a.time.qkv.weight, b.time.qkv.weight)
        assert torch.equal(a.mlp[0].weight, b.mlp[0].weight)
    z = torch.randn(1, 2, *PATCH_GRID, 192)
    block = model.blocks[0]
    y = block(z)
    changed = z.clone()
    changed[:, 1] += torch.randn_like(changed[:, 1])
    torch.testing.assert_close(y[:, 0], block(changed)[:, 0])
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in block.parameters())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.isfinite(block(z)).all()


def test_local_has_no_shortcut_across_edges():
    mix = build("local").blocks[0].mix
    z = torch.randn(1, 1, *PATCH_GRID, 192, requires_grad=True)
    mix(z)[0, 0, 0, 0, 0].square().sum().backward()
    mask = z.grad.abs().sum(-1) > 0
    assert mask.sum() == 8 and mask[0, 0, :2, :2, :2].all()


def test_fno_independent_modes_and_real_reconstruction():
    mix = Fourier()
    waves = modes()
    assert len(set(waves)) == 64 and waves[0] == (0, 0, 0)
    assert not any(tuple(-j for j in k) in waves for k in waves[1:])
    with torch.no_grad():
        mix.dc.copy_(torch.eye(32))
        mix.maps.zero_()
        mix.maps[..., 0].copy_(torch.eye(32))
    grid = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float32) / n for n in PATCH_GRID), indexing="ij"
    )
    k = waves[-1]
    wave = 2 * math.pi * sum(j * t for j, t in zip(k, grid, strict=True))
    x = (
        (1 + wave.cos() + wave.sin())[None, None, ..., None]
        .expand(1, 1, *PATCH_GRID, 32)
        .contiguous()
    )
    torch.testing.assert_close(mix.mix(x), x, atol=3e-6, rtol=1e-5)
    y = (2 * math.pi * 7 * grid[0]).cos()[None, None, ..., None].expand_as(x).contiguous()
    assert mix.mix(y).abs().max() < 3e-6


def test_faft_all_bins_including_dc_and_nyquist():
    mix = Binormal()
    with torch.no_grad():
        mix.ends.copy_(torch.eye(32))
        mix.middle.zero_()
        mix.middle[..., 0].copy_(torch.eye(32))
    z = torch.randn(1, 1, *PATCH_GRID, 96)
    torch.testing.assert_close(mix(z), z)


def test_faft_shift_sign_and_reverse_crossing():
    # q=2.6 winds +7.8 sector widths, so y_source = y_target - 7.8 periods.
    assert shift_periods(0.0) == pytest.approx(0.2)
    y = torch.arange(12, dtype=torch.float64) / 12
    offsets = torch.tensor([0.2, -0.25], dtype=torch.float64)
    phase = phases(offsets, 12)
    for k in range(7):
        wave = (
            (2 * math.pi * k * y)
            .cos()
            .float()[None, None, None, :, None]
            .expand(1, 1, 2, 12, 1)
            .contiguous()
        )
        for sign, p in [(1, phase), (-1, phase.conj())]:
            target = (2 * math.pi * k * (y + sign * offsets[:, None])).cos().float()
            torch.testing.assert_close(
                translate(wave, p)[0, 0, :, :, 0], target, atol=2e-6, rtol=1e-5
            )


def test_faft_extra_edges_only_on_closed_lines():
    torch.manual_seed(17)
    net = ParallelAttention(shifted=True)
    torch.manual_seed(17)
    control = ParallelAttention(shifted=False)
    x = torch.randn(1, 1, *PATCH_GRID, 96)
    a, b = net(x), control(x)
    torch.testing.assert_close(a[:, :, CLOSED:], b[:, :, CLOSED:])
    torch.testing.assert_close(a[:, :, :CLOSED, :, 1:-1], b[:, :, :CLOSED, :, 1:-1])
    assert not torch.allclose(a[:, :, :CLOSED, :, 0], b[:, :, :CLOSED, :, 0])
    lo, hi = net.halos(x).unbind(-2)
    torch.testing.assert_close(lo, translate(x[:, :, :CLOSED, :, -1], net.phase.conj()))
    torch.testing.assert_close(hi, translate(x[:, :, :CLOSED, :, 0], net.phase))
    open_lines = x[:, :, CLOSED:]
    torch.testing.assert_close(
        a[:, :, CLOSED:], super(ParallelAttention, net).forward(open_lines, 4)
    )
