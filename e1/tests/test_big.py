from dataclasses import replace

import pytest
import torch

from forecast import big
from forecast.comparison import build as comparison
from forecast.fit import EarlyStop, artifacts


def test_big_target_budget():
    plan = big.schedule()
    assert plan.batch == big.REFERENCE.history == 4 and plan.horizon == 1
    assert (plan.updates, plan.warmup) == (250_000, 5000)
    assert plan.updates * plan.batch == big.TARGETS == 1_000_000
    assert plan.multiplier(4999) == 1 and plan.multiplier(249999) == pytest.approx(0.1)
    assert plan.initialization == "scratch" and plan.parent_sha256 is None
    assert len(set(artifacts(plan))) == 716
    first = set(artifacts(plan, through=25_000))
    assert "recover/25000.pt" in first and "scores/50000.json" not in first
    with pytest.raises(ValueError):
        list(artifacts(plan, through=2_500))
    with pytest.raises(ValueError):
        big.build("faft")
    with pytest.raises(ValueError):
        big.build("l", history=8)


@pytest.mark.parametrize(
    ("size", "width", "inner", "params"),
    [("m", 192, 96, 3615240), ("l", 320, 160, 9711752), ("xl", 544, 288, 28049704)],
)
def test_faft_zero_widths(size, width, inner, params):
    torch.manual_seed(17)
    model = big.build(size)
    assert model.variant == "faft-zero" and len(model.blocks) == 6
    assert sum(p.numel() for p in model.parameters()) == params
    for block in model.blocks:
        a = block.mix
        assert a.down.out_features == a.up.in_features == inner
        assert a.binormal.groups == inner // 32
        assert a.radial.heads == a.parallel.heads == inner // 16
        assert block.time.heads == width // 32
        assert torch.all(a.parallel.phase == 1)
    torch.manual_seed(17)
    base = comparison({"m": "faft-zero", "l": "large", "xl": "xl"}[size])
    for k, v in model.state_dict().items():
        if size == "m" or ".mix." not in k:
            assert torch.equal(v, base.state_dict()[k])
    x = torch.randn(1, 2, 18, 12, 8, width)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model.blocks[0](x).square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.blocks[0].parameters()
    )


def test_double_budget_is_a_rescheduled_fit_not_a_prefix(monkeypatch):
    plan = big.schedule(targets=400_000)
    assert big.DOUBLE_TARGETS == 400_000
    assert plan == replace(
        big.schedule(), updates=100_000, warmup=2000, select_at=(25_000, 50_000, 75_000, 100_000)
    )
    assert plan.updates * plan.batch == 400_000
    assert plan.multiplier(1999) == 1
    assert plan.multiplier(99_999) == pytest.approx(0.1)
    assert big.schedule().multiplier(99_999) > plan.multiplier(99_999)
    assert len(set(artifacts(plan))) == 290
    for invalid in (100_000, 200_000, 400_000.0, 1_000_001):
        with pytest.raises(ValueError):
            big.schedule(targets=invalid)
    monkeypatch.setattr(big.scan, "launch", lambda *args, **kwargs: kwargs)
    for size in big.SIZES:
        args = big.launch(None, None, "test", None, None, size=size, targets=400_000)
        assert args["plan"] == plan and args["setting"] == big.REFERENCE
        assert args["factory"].args == (size,) and args["early_stop"] == big.STOP
        assert big.launch(None, None, "test", None, None, size=size)["plan"] == big.schedule()


def test_stop_requires_sustained_deterioration_on_full_panel():
    def check(*losses):
        records = []
        for value in losses:
            records.extend(
                [{"scope": "monitor", "valid_loss": 0}, {"scope": "full", "valid_loss": value}]
            )
        return big.STOP.triggered(records)

    assert not check(1, 1.1, 1.2)
    assert not check(1, 1.1, 1.01, 1.2)
    assert not check(1, 1.2, 1.3, 0.92)
    assert check(1, 1.1, 0.9, 0.92, 0.93, 0.95)
    assert not check(1, 1, 1, 1)
    with pytest.raises(FloatingPointError):
        check(1, float("nan"))
    with pytest.raises(ValueError):
        EarlyStop(0, 0)
    with pytest.raises(ValueError):
        replace(big.STOP, relative_rise=-0.01)
