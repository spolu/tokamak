"""Exercise the checkpoint boundary and replay instrumentation on small CPU fixtures."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

import xl_batch
import xxl_deep
from forecast import e5_inputs, e5_probe, e5_repeat, e5_run, startup


@pytest.mark.parametrize(
    "config,run,world",
    [(xl_batch, xl_batch.B4, 4), (xl_batch, xl_batch.B8, 4), (xxl_deep, xxl_deep.RUN, 8)],
)
def test_production_boundary_checks_batch_size_and_rng(config, run, world, monkeypatch):
    plan = replace(config.schedule(run), updates=24, recover_every=12, select_at=(12, 24))
    sizes = [61 + j for j in range(220)]
    reference = e5_inputs.serial(sizes, plan)
    rng = np.random.default_rng(plan.seed)
    for i in (12, 24):
        batches = [startup.draw_batch(rng, sizes, plan.batch) for _ in range(plan.recover_every)]
        ranks = []
        for rank in range(world):
            sl = config.rank_slice(run, rank)
            ranks.append(torch.tensor([(ids[sl], t[sl]) for ids, t in batches]))

        def gather(out, local, parts=ranks):
            torch.testing.assert_close(local, parts[0])
            out[:] = parts

        monkeypatch.setattr(e5_probe.dist, "all_gather", gather)
        local = ranks[0].tolist()
        entry = reference[str(i)]
        e5_run.check_interval(local, rng, "cpu", world, plan, entry)
        with pytest.raises(ValueError, match="Sampler divergence"):
            e5_run.check_interval(local, rng, "cpu", world, plan, entry | {"sampler": "bad"})
        ranks[-1][0, 0, 0] += 1
        with pytest.raises(ValueError, match="Sampler divergence"):
            e5_run.check_interval(local, rng, "cpu", world, plan, entry)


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
    assert xxl_deep.DETERMINISTIC
    assert e5_repeat.policy()["strict_algorithms"]
    assert e5_repeat.policy()["cudnn_sdp"]
    assert not e5_repeat.policy()["fill_uninitialized_memory"]
    assert e5_repeat.digest(torch.zeros(3).bfloat16()) != e5_repeat.digest(torch.zeros(3))
    assert e5_repeat.digest(torch.tensor(1.0)) != e5_repeat.digest(torch.tensor([1.0]))
