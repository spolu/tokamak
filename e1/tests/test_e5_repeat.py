"""Exercise deterministic replay instrumentation on small CPU fixtures."""

from copy import deepcopy

import pytest
import torch

import deep_xl
from forecast import e5_repeat


def test_trace_preserves_ordinary_adamw_and_reports_changed_gradients(monkeypatch):
    torch.manual_seed(17)
    net = torch.nn.Linear(4, 3)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
    batch = torch.randn(2, 4)

    def step():
        opt.zero_grad(set_to_none=True)
        pred = net(batch)
        loss = pred.square().mean()
        loss.backward()
        opt.step()
        return loss.item()

    step()
    model, optimizer = deepcopy(net.state_dict()), deepcopy(opt.state_dict())

    def restore():
        net.load_state_dict(model)
        opt.load_state_dict(deepcopy(optimizer))

    expected = step()
    weights = deepcopy(net.state_dict())
    restore()
    value, first = e5_repeat.trace(step, net, opt)
    assert value == expected and set(first) == set(e5_repeat.CHECKS)
    for k, v in net.state_dict().items():
        assert torch.equal(v, weights[k])
    assert first["local_gradient"] == first["reduced_gradient"]
    restore()
    assert e5_repeat.trace(step, net, opt) == (value, first)
    restore()
    batch[0, 1] += 1
    _, changed = e5_repeat.trace(step, net, opt)
    assert first["weights_before"] == changed["weights_before"]
    assert first["optimizer_before"] == changed["optimizer_before"]

    def collect(out, row):
        out[:] = [[], row]

    monkeypatch.setattr(e5_repeat.dist, "all_gather_object", collect)
    checks = e5_repeat.compare(first, changed, 2)
    assert checks["prediction"] == checks["local_gradient"] == checks["weights_after"] == [1]
    assert not checks["weights_before"] and not checks["optimizer_before"]
    assert not net._forward_hooks and all(not p._backward_hooks for p in net.parameters())


def test_strict_resume_policy_requires_explicit_launcher_configuration(monkeypatch):
    monkeypatch.delenv("NCCL_ALGO", raising=False)
    with pytest.raises(RuntimeError, match="environment"):
        e5_repeat.configure()
    assert deep_xl.DETERMINISTIC
    assert e5_repeat.policy()["strict_algorithms"]
    assert e5_repeat.policy()["cudnn_sdp"]
    assert not e5_repeat.policy()["fill_uninitialized_memory"]
    assert e5_repeat.digest(torch.zeros(3).bfloat16()) != e5_repeat.digest(torch.zeros(3))
    assert e5_repeat.digest(torch.tensor(1.0)) != e5_repeat.digest(torch.tensor([1.0]))
