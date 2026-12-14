from pathlib import Path

import pytest
import torch


@pytest.fixture
def cd(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import cd_model

    return cd_model


def make(cd, name, *, invalid=False):
    torch.manual_seed(19)
    mean = torch.zeros(259)
    mean[-3:] = torch.tensor([0.84, 0.0, 0.0 if invalid else 1.0])
    mean[0] = 1.0
    basis = torch.zeros(256, 65 * 65)
    r = torch.linspace(0.06, 1.98, 65)
    z = torch.linspace(-2, 2, 65)
    basis[0] = (((r - 0.84) ** 2 + z[:, None] ** 2) / 0.45**2).flatten()
    decoder = cd.loss.Objective(basis, mean, torch.ones(259) * 0.01, [1, 1, 1], [0.0625, 0.03])
    model = cd.Model(name, decoder, [430.0, 2.0e19], [315.0, 1.3e19])
    # Analytic predictions independent of the sensor stream; never a label input.
    with torch.no_grad():
        model.global_heads.weight[115:].zero_()
    return model, decoder


def inputs():
    from cd_data import Inputs

    x = torch.randn(2, 10, 120, 2)
    s = torch.randn(2, 10, 115)
    x[1] = s[1] = float("nan")
    a = torch.randn(2, 220, 4)
    t = ((torch.arange(220, dtype=torch.float64) - 20) / 4000)[None, :, None].expand_as(a)
    return Inputs(
        x,
        s,
        torch.linspace(0.30, 1.49, 120).expand(2, -1),
        a,
        t,
        torch.zeros(2, dtype=t.dtype),
        torch.full((2,), 0.015),
        torch.tensor([True, False]),
    )


def test_paired_initialization_and_counts(cd):
    prior = {}
    for step in (0, 2, 3, 1, 4, 5):
        c, _ = make(cd, f"C2.{step}")
        d, _ = make(cd, f"D2.{step}")
        counts = [sum(p.numel() for p in net.parameters()) for net in (c, d)]
        if step == 0:
            assert counts == [3030480, 3030864]
        assert counts[1] - counts[0] == 384
        for key, p in c.state_dict().items():
            if not key.startswith("spatial."):
                assert torch.equal(d.state_dict()[key], p)
            if key in prior:
                assert torch.equal(prior[key], p)
        prior = c.state_dict()


@pytest.mark.parametrize("arm", "CD")
@pytest.mark.parametrize("step", (0, 2, 3, 1, 4, 5))
def test_isolation_and_gradients(cd, arm, step):
    import cd_smoke

    name = f"{arm}2.{step}"
    net, obj = make(cd, name)
    x = inputs()
    cd_smoke.invariants(net, x)
    pred = net(*x)
    route = pred.diagnostics
    assert route.shell.any().item() == (step in (4, 5))
    assert route.physical.any().item() == (step in (1, 4, 5))
    assert not route.shell[1].any()
    assert torch.isfinite(pred.forecast).all()
    if step in (4, 5):
        assert route.confined[0].sum() > 60 and route.defect.max() < 1e-5
        assert torch.equal(route.shell[0], route.confined[0])
    target = cd.loss.Targets(
        torch.zeros_like(x.profiles),
        x.profiles,
        x.sensors,
        torch.zeros(2, 10, 65, 65),
        obj.mean[-3:].expand(2, 10, 3),
        torch.zeros(2, 10, 32, 2),
    )
    masks = cd.loss.Masks(
        torch.ones(2, 10, 120, 1, dtype=torch.bool), torch.ones_like(x.sensors, dtype=torch.bool)
    )
    parts = cd.Objective(obj, name)(pred, target, masks, cd.loss.counts(target, masks))
    parts.total().backward()
    for key, p in net.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), key
    if step in (4, 5):
        assert net.transport.rates.weight.grad.abs().max() > 0
    if step == 5:
        assert net.transport.chi.weight.grad.abs().max() > 0


def test_exact_bypass_and_no_forced_symmetry(cd):
    x = inputs()
    with torch.no_grad():
        outputs = [make(cd, f"D2.{k}", invalid=True)[0](*x) for k in cd.ORDER]
    for a, b in ((0, 1), (1, 2), (3, 4), (4, 5)):
        assert torch.equal(outputs[a].forecast, outputs[b].forecast)
    assert not torch.equal(outputs[2].forecast[0], outputs[3].forecast[0])
    assert torch.equal(outputs[2].forecast[1], outputs[3].forecast[1])
    assert not outputs[-1].diagnostics.shell.any()
    w = cd.kernel(
        torch.tensor([[0.5]]), torch.tensor([[0.5, 0.9, 0.5]]), torch.tensor([[True, True, True]]), 0.04
    )
    torch.testing.assert_close(w, torch.tensor([[[0.5, 0.0, 0.5]]]))


def test_no_label_argument_and_actuator_cut(cd):
    import inspect

    net, _ = make(cd, "D2.5")
    assert list(inspect.signature(net.forward).parameters) == [
        "history",
        "sensors",
        "radii",
        "trace",
        "times",
        "cut",
        "height",
        "calibrated",
    ]
    x = inputs()
    times = x.times.clone()
    times[:, :20] = 0
    y = x._replace(times=times)
    with torch.no_grad():
        a = net(*y)
        b = net(*y._replace(actuators=torch.full_like(x.actuators, torch.nan)))
    assert torch.equal(a.forecast, b.forecast)
