import math
from pathlib import Path

import pytest
import torch


@pytest.fixture
def p(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import cd_physics

    return cd_physics


def circle():
    r = torch.linspace(0.06, 1.98, 65, dtype=torch.float64)
    z = torch.linspace(-2, 2, 65, dtype=torch.float64)
    field = ((r - 1.02).square() + z[:, None].square()) / 0.55**2
    return field, r


def test_discrete_divergence_and_axis(p):
    psi, r = circle()
    field = (psi + 0.01 * torch.randn_like(psi)).requires_grad_()
    br, bz = p.poloidal(field)
    div = (
        torch.gradient(r * br, spacing=(p.DR,), dim=(-1,))[0] / r
        + torch.gradient(bz, spacing=(p.DZ,), dim=(-2,))[0]
    )
    assert div.abs().max() < 1e-10
    axis = torch.tensor([[[1.02, 0, 1.0]]], dtype=psi.dtype)
    assert p.consistency(psi[None, None], axis, torch.ones(3)).item() < 1e-5
    err = p.consistency(field[None, None], axis, torch.ones(3)).mean()
    err.backward()
    assert field.grad.isfinite().all() and field.grad.abs().max() > 0


def test_signed_geometry_torus_and_failures(p):
    psi, r = circle()
    fields = torch.stack([psi, -psi, psi, psi, psi.clone(), psi.clone()])
    fields[4, 32:, 32] = 0  # open channel to the top
    fields[5, 32, 32] = torch.nan
    axes = psi.new_tensor([[1.02, 0, level] for level in (1, -1, 0, 10, 1, 1)])
    geom, norm = p.surfaces(fields[:, None], axes[:, None], r.expand(6, -1), psi.new_zeros(6))
    assert geom.confidence[:, 0, 0].gt(0).tolist() == [True, True, False, False, False, False]
    assert not geom.inside[2:].any()
    assert torch.equal(geom.rho[0], geom.rho[1])
    assert geom.branch[0, 0, 20] == -1 and geom.branch[0, 0, 44] == 1
    assert geom.rho[0, 0, 20].item() == pytest.approx(geom.rho[0, 0, 44].item())
    v, a, ok = p.shells(norm, axes[:, :2])
    assert ok[:2].all() and (v > 0).all()
    assert v[0].sum().item() == pytest.approx(2 * math.pi**2 * 1.02 * 0.55**2, rel=0.01)
    assert a[0, -1].item() == pytest.approx(4 * math.pi**2 * 1.02 * 0.55, rel=0.01)


def test_balance_sources_edge_positivity_and_gradients(p):
    initial = torch.rand(4, 64, 2, dtype=torch.float64) + 0.01
    faces = torch.randn(4, 10, 64, 2, dtype=initial.dtype) * 100
    sources = torch.randn_like(faces) * 50
    for flows, net in ((0 * faces, 0 * sources), (faces, sources)):
        flows.requires_grad_()
        net.requires_grad_()
        result = p.advance(initial, flows, net)
        change = (result.sources.sum(2) - result.faces[:, :, -1]).cumsum(1) * p.DT
        assert (result.inventory > 0).all() and not result.faces[:, :, 0].any()
        torch.testing.assert_close(
            result.inventory.sum(2), initial.sum(1)[:, None] + change, atol=1e-10, rtol=0
        )
        if not flows.any():
            assert torch.equal(result.inventory, initial[:, None].expand_as(result.inventory))
        else:
            assert (result.limiter < 1).any()
        result.inventory.square().mean().backward()
        assert flows.grad.isfinite().all() and net.grad.isfinite().all()
    f = torch.tensor([[[[1.0, -1.0], [2.0, -2.0]]]])
    s = torch.tensor([[[[0.0, 0.0], [1.0, -1.0]]]])
    traj = p.advance(torch.ones(1, 2, 2), f, s)
    torch.testing.assert_close(traj.inventory, torch.tensor([[[[0.995, 1.005], [1.0, 1.0]]]]))


def test_units_and_flux_power(p):
    state = torch.tensor([[[1.0, 2.0], [1.0, 1.0], [1.0, 1.0]]])
    t, n = p.observables(state).unbind(-1)
    torch.testing.assert_close(1.5 * p.EV * n * t, state[..., 1] * p.U0)
    q = p.conduction(state, torch.ones_like(n), 2 * torch.ones_like(n), torch.ones(1, 1, 2))
    torch.testing.assert_close(q, torch.tensor([[[8 / 3, 0.0]]]))
    assert (p.positive(torch.tensor([-1e4, 0.0, 1.0])) > 0).all()


def test_calibration_not_inferred_from_scale(p):
    from cd_data import diagnostic

    ts = {
        "major_radius": {"units": "m"},
        "t_e": {"units": "eV", "uda_name": "AYC_TE"},
        "n_e": {"units": "u * a", "uda_name": "AYC_NE"},
    }
    assert diagnostic(ts) == [0.0145, False]
    ts["n_e"]["units"] = "1 / m ** 3"
    assert diagnostic(ts) == [0.0145, True]
    ts["t_e"]["uda_name"] = "ATM_TE"
    with pytest.raises(ValueError):
        diagnostic(ts)
