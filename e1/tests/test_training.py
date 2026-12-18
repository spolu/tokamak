import numpy as np
import pytest
import torch

from forecast.model import AxialT
from forecast.stats import Scales, Transform
from forecast.training import contract, resume, save, tensors, update


def make(seed, heads=3):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = AxialT(grid=(4, 4, 4), width=24, heads=heads, depth=1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10)

    def identity(n):
        return Transform(np.zeros(n), np.ones(n), np.zeros(n, dtype=bool))

    scales = Scales("pilot", ("fake",), identity(9), identity(11), identity(3))
    pin = contract(model, scales, revision="test", settings={"seed": 17, "horizon": 1, "batch": 2})
    return {
        "model": model,
        "optimizer": opt,
        "scheduler": scheduler,
        "rng": np.random.default_rng(seed),
        "identity": pin,
    }


def advance(model, optimizer, scheduler, rng, identity):
    inputs = rng.normal(size=(2, 8, 9, 4, 4, 4)).astype("f4")
    static = rng.normal(size=(2, 11, 4, 4, 4)).astype("f4")
    x, g = tensors((inputs, static), "cpu")
    batch = (x, g, torch.randn(2, 3), torch.randn_like(x[:, :1]))
    loss, norm = update(model, optimizer, batch)
    scheduler.step()
    return loss, norm, scheduler.get_last_lr()


def test_save_and_resume_match_uninterrupted(tmp_path):
    a = make(17)
    advance(**a)
    path = tmp_path / "step1.pt"
    h = save(path, step=1, **a)
    expected = [advance(**a) for _ in range(2)]
    with pytest.raises(FileExistsError):
        save(path, step=3, **a)
    with pytest.raises(ValueError, match="checksum"):
        resume(path, "0" * 64, **make(71))
    with pytest.raises(ValueError, match="Incompatible"):
        resume(path, h, **make(71, heads=2))
    b = make(99)
    assert resume(path, h, **b) == 1
    assert [advance(**b) for _ in range(2)] == expected
    for p, q in zip(a["model"].parameters(), b["model"].parameters(), strict=True):
        assert torch.equal(p, q)


def test_nonfinite_loss_never_updates():
    state = make(17)
    model = state["model"]
    before = [p.detach().clone() for p in model.parameters()]
    batch = (
        torch.ones(1, 8, 9, 4, 4, 4),
        torch.zeros(1, 11, 4, 4, 4),
        torch.ones(1, 3),
        torch.full((1, 1, 9, 4, 4, 4), float("nan")),
    )
    with pytest.raises(FloatingPointError):
        update(model, state["optimizer"], batch)
    assert all(torch.equal(x, y) for x, y in zip(before, model.parameters(), strict=True))
