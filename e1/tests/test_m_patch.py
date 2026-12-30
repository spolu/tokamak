from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import m_patch as mp
import xl_start
from forecast import big, e5_inputs, e5_probe, e5_run, model, startup, training
from forecast.patches import patchify, unpatchify
from freerun import stripe


@pytest.mark.parametrize("name", mp.RUNS)
def test_invertible_patch_order_and_native_dims(name):
    patch = mp.PATCHES[name]
    x = torch.arange(2 * 9 * 36 * 24 * 16).reshape(2, 9, 36, 24, 16)
    z = patchify(x, patch)
    assert z.shape == (2, 36 // patch[0], 24 // patch[1], 16 // patch[2], 9 * np.prod(patch))
    assert torch.equal(
        z[0, 1, 2, 3],
        x[
            0, :, patch[0] : 2 * patch[0], 2 * patch[1] : 3 * patch[1], 3 * patch[2] : 4 * patch[2]
        ].flatten(),
    )
    assert torch.equal(unpatchify(z, patch), x)
    if name == "m111":
        assert torch.equal(z, x.movedim(1, -1))


@pytest.mark.parametrize("name", mp.RUNS)
def test_layout_halos_spectrum_and_forward(name):
    net = mp.build(name)
    assert sum(p.numel() for p in net.parameters()) == mp.PARAMETERS[name]
    x, y, z = net.tokens
    assert (x, y, z) == tuple(a // b for a, b in zip((36, 24, 16), mp.PATCHES[name], strict=True))
    for block in net.blocks:
        att = block.mix.parallel
        fft = block.mix.binormal
        assert att.closed * net.patch[0] == 12 and att.phase.shape == (x // 3, y // 2 + 1)
        assert att.allowed.shape == (z, z + 2) and att.allowed[:, :z].all()
        assert att.allowed[0, z] and att.allowed[-1, z + 1] and att.allowed[:, z:].sum() == 2
        assert fft.middle.shape == (y // 2 - 1, 3, 32, 32, 2)
    a = torch.randn(1, 1, x, y, z, 96)
    lo, hi = att.halos(a).unbind(-2)
    torch.testing.assert_close(lo, a[:, :, : x // 3, :, -1])
    torch.testing.assert_close(hi, a[:, :, : x // 3, :, 0])
    with torch.no_grad():
        eye = torch.eye(32)
        fft.ends.copy_(eye.expand_as(fft.ends))
        fft.middle.zero_()
        fft.middle[..., 0].copy_(eye.expand_as(fft.middle[..., 0]))
        torch.testing.assert_close(fft(a), a)
        yhat = net(
            torch.randn(1, 4, 9, 36, 24, 16), torch.randn(1, 11, 36, 24, 16), torch.randn(1, 3)
        )
        assert yhat.shape == (1, 9, 36, 24, 16) and torch.isfinite(yhat).all()


def test_patched_control_matches_seeded_m():
    torch.manual_seed(17)
    ref = big.build("m")
    torch.manual_seed(17)
    net = mp.build("m222")
    assert all(torch.equal(v, ref.state_dict()[k]) for k, v in net.state_dict().items())
    assert net.history == ref.history == 4
    with torch.no_grad():
        batch = (
            torch.randn(1, 4, 9, 36, 24, 16),
            torch.randn(1, 11, 36, 24, 16),
            torch.randn(1, 3),
        )
        assert torch.equal(net(*batch), ref(*batch))


def test_bindings_and_sampler(monkeypatch):
    for roster in [mp.LADDER, mp.NATIVE]:
        spec = mp.Panel(roster)
        assert tuple(spec.RUNS) == roster
        for k in roster:
            assert spec.schedule(k) == xl_start.schedule("xl-c4-boost")
            assert spec.DEVICES[k] == tuple(range(8))
        with monkeypatch.context() as m:
            for mod in (e5_run, e5_probe):
                m.setattr(mod, "e5", mod.e5)
            spec.bind()
            assert e5_run.e5 is e5_probe.e5 is spec
            assert (
                spec.OBJECTIVE == "mse"
                and training.rollout_loss
                is e5_run.rollout_loss
                is e5_probe.rollout_loss
                is model.rollout_loss
            )
            for k in roster:
                assert len(list(e5_run.artifacts(k))) == 958
            with pytest.raises(ValueError):
                spec.bind()
    for bad in ((), ("m122",), ("m111", "m222"), tuple(reversed(mp.LADDER))):
        with pytest.raises(ValueError):
            mp.Panel(bad)


def test_eight_ranks_match_global_draws(monkeypatch):
    plan = replace(mp.schedule("m111"), updates=16, recover_every=8, select_at=(8, 16))
    sizes = list(range(120, 340))
    table = e5_inputs.serial(sizes, plan)
    rng, extra = startup.streams(plan)
    for step in (8, 16):
        draws = [startup.draw_batch(rng, sizes, 8, extra=extra) for _ in range(8)]
        parts = []
        for rank in range(8):
            sl = mp.rank_slice("m111", rank)
            local = [e5_probe.partition(draw, 8, rank, 8) for draw in draws]
            assert local == [(ids[sl], t[sl]) for ids, t in draws]
            parts.append(torch.tensor(local))

        def gather(out, local, parts=parts):
            assert torch.equal(local, parts[0])
            for buf, row in zip(out, parts, strict=True):
                buf.copy_(row)

        monkeypatch.setattr(e5_probe.dist, "all_gather", gather)
        e5_run.verify_draws(parts[0].tolist(), "cpu", 8, plan, rng, table[str(step)], extra=extra)
    with pytest.raises(ValueError):
        e5_probe.partition(([0] * 4, [1] * 4), 8, 0, 4)
    with pytest.raises(ValueError):
        mp.rank_slice("m111", 8)


def test_stripe_even_odd_nonpositive_and_stop():
    for k in (1, 22, 23, 33):
        a = np.ones((100, 36))
        a[:, k : k + 2] = 0.2
        row = stripe.census(a)
        assert row["starts"] == [k] and row["below_half"] and abs(row["minimum"] - 0.2) < 1e-12
    a[:] = -1
    assert stripe.census(a)["status"] == "nonpositive_shoulders"
    with pytest.raises(ValueError):
        stripe.census(a[:99])
    b = np.ones((2, 9, 36, 24, 16), dtype=float)
    b[0, 1, 22, 1, 8] = 0
    b[0, 1, 22, 1, 15] = -2
    z = stripe.columns(b)
    assert z["grid_bad"][0, 1, 22] == 2 and z["mid_bad"][0, 1, 22] == 1
    assert z["mid"][0, 1, 22] == 23 / 24


def test_stripe_alignment_and_numerical_stop():
    truth = np.broadcast_to(np.ones((1, 9, 36, 1, 1)), (559, 9, 36, 24, 16))

    def record(origin, n):
        return {
            "origin": origin,
            "frame": np.arange(origin + 1, origin + n + 1),
            "standardized": np.zeros((n, 9, 36, 1, 1)),
            "failure": "",
        }

    cold, warm = record(0, 558), record(458, 100)
    cold["standardized"][399:499, 1, 22:24] = -0.97
    warm["standardized"][:, 1, 23:25] = -0.96
    records = {"cold": cold, "warm": warm}
    for r in records.values():
        r["standardized"] = np.broadcast_to(r["standardized"], (len(r["frame"]), 9, 36, 24, 16))
    scale = SimpleNamespace(mean=np.ones(9), std=np.ones(9))
    result, extra = stripe.diagnostic(truth, records, scale)
    assert result["age"]["model"]["starts"] == [22] and result["age"]["model"]["below_half"]
    assert not result["tail"]["model"]["below_half"]
    assert result["warm"]["model"]["starts"] == [23]
    assert extra["stripe_warm_grid"].shape == (100, 2, 36)
    cold["failure"] = "nonfinite"
    result, extra = stripe.diagnostic(truth, records, scale)
    assert (
        result["tail"]["model"] == {"status": "incomplete"} and len(extra["stripe_cold_mid"]) == 557
    )


def test_uneven_eight_rank_score_counts_all_forecasts(monkeypatch):
    class Fake:
        patch = (1, 1, 1)

        def eval(self):
            pass

        def __call__(self, h, g, c):
            return h[:, -1]

    class Host:
        sizes = [560] * 220
        device = "cpu"

        def batch(self, ids, t, h):
            assert len(ids) == len(t) == 4
            x = torch.zeros(4, 4, 1)
            return x, None, None, x[:, :h]

    counts = []

    def reduce(buf):
        if buf.dtype == torch.int64:
            counts.append(buf.item())
            buf.fill_(17600)

    monkeypatch.setattr(e5_probe.dist, "all_reduce", reduce)
    monkeypatch.setattr(e5_probe, "aligned_clock", lambda: 0)
    monkeypatch.setattr(e5_probe, "slowest", lambda start, device: 2)
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: torch.no_grad())
    for i in range(8):
        assert e5_probe.score(Fake(), Host(), i, 8, lambda: None) == 8800
    assert counts == [2240] * 4 + [2160] * 4 and sum(counts) == 17600
