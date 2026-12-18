import pytest
import torch

from forecast.model import AxialT
from forecast.probe import SCHEDULE, fixed_batch, matches_gpu, precision, probe


def test_synthetic_precision_and_fixed_batch():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    m = AxialT(grid=(4, 4, 4), width=24, heads=3, depth=1)
    batch = (
        torch.randn(1, 8, 9, 4, 4, 4),
        torch.randn(1, 11, 4, 4, 4),
        torch.randn(1, 3),
        torch.randn(1, 1, 9, 4, 4, 4),
    )
    before = [p.detach().clone() for p in m.parameters()]
    check = precision(m, batch)
    assert check["relative_loss_delta"] < 0.02 and check["gradient_cosine"] > 0.98
    for p, q in zip(m.parameters(), before, strict=True):
        assert p.grad is None and torch.equal(p, q)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    lr = torch.optim.lr_scheduler.ConstantLR(opt, factor=1, total_iters=32)
    calls = []
    result = fixed_batch(m, opt, batch, lambda: calls.append(1), scheduler=lr)
    assert len(calls) == result["updates"] == lr.last_epoch == 32
    assert result["after"] < result["before"]


def test_gpu_selection_is_explicit():
    name = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    assert matches_gpu("rtx6000b", name)
    assert not matches_gpu("h100", name)
    assert not matches_gpu("rtx6000b", "NVIDIA RTX 6000 Ada Generation")
    assert not matches_gpu("rtx6000b", "NVIDIA RTX PRO 4500 Blackwell")
    assert matches_gpu("rtx4500b", "NVIDIA RTX PRO 4500 Blackwell")
    assert not matches_gpu("rtx4500b", name)
    assert not matches_gpu("rtx4500b", "NVIDIA RTX 4500 Ada Generation")
    assert not matches_gpu("rtx6000b", "NVIDIA H100 PCIe")
    assert matches_gpu("h100", "NVIDIA H100 PCIe")


def test_probe_scope_and_hold(tmp_path, monkeypatch):
    assert [h for h, *_ in SCHEDULE] == [1, 4, 16, 64]
    assert sum(len(sizes) * (warmup + timed) for _, sizes, warmup, timed in SCHEDULE) == 87
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    with pytest.raises(RuntimeError, match="one visible"):
        probe(tmp_path)
    (tmp_path / "HOLD").touch()
    with pytest.raises(RuntimeError, match="HOLD"):
        probe(tmp_path)
