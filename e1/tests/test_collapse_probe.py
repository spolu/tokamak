import numpy as np
import pytest
import torch
from e0 import moment9
from results.E5.shaping.collapse import diagnose as d

from collapse_probe import BAND, branches, perturb, response, wave


def test_pulse_phase_not_amplitude_or_support_changes():
    a, b = wave(0), wave(1)
    assert torch.equal(a.roll(1), b) and a @ b == 0
    assert torch.equal(a[::2], a[1::2]) and torch.equal(b[::2], -b[1::2])
    x = torch.zeros(8, 9, 36, 24, 16)
    for phase in (0, 1):
        y = perturb(x, 2.0, phase, 1)
        assert y.count_nonzero() == 8 * 24 * 16
        assert y[-1, 8, BAND].mean() == 0
        assert y[-1, 8, BAND].abs().eq(0.5).all()
    assert not x.any()
    with pytest.raises(ValueError):
        wave(2)


def test_pulse_difference_uses_both_signs_and_autonomous_feedback():
    class Frozen(torch.nn.Module):
        def forward(self, history, geo, ctrl):
            return 0.1 + 2 * history[:, -1]

    z = torch.zeros(8, 9, 36, 24, 16)
    calls = []
    args = Frozen().eval(), z, z[0], torch.zeros(3), np.ones(9), lambda: calls.append(1)
    for phase, dphi in response(*args, steps=2):
        assert not dphi[:, :2].any()
        for k in range(2):
            torch.testing.assert_close(dphi[k, 2, BAND, 0, 0], wave(phase).double() * 2 ** (k + 1))
    assert len(calls) == 8


def test_two_rewinds_are_orthogonal_and_keep_moments_and_fluctuations():
    x = torch.randn(8, 9, 36, 24, 16, generator=torch.Generator().manual_seed(7))
    ref = torch.arange(8).double()
    a = dict(branches(x, ref))
    assert a["original"] is x
    changes = []
    for key in ("centers", "contrasts"):
        delta = a[key] - x
        assert not delta[:, :8].any() and not delta[:, 8, :4].any() and not delta[:, 8, 12:].any()
        band = delta[:, 8, BAND]
        mean = band.mean((2, 3), keepdim=True)
        torch.testing.assert_close(band, mean.expand_as(band))
        changes.append(mean.flatten())
    c, r = changes
    torch.testing.assert_close(c.norm(), r.norm())
    torch.testing.assert_close(c[::2], c[1::2])
    torch.testing.assert_close(r[::2], -r[1::2])
    after = a["contrasts"][:, 8, BAND].double().mean((2, 3))
    torch.testing.assert_close(after[:, 1::2] - after[:, ::2], (ref[1::2] - ref[::2]).expand(8, 4))
    with pytest.raises(ValueError):
        list(branches(torch.zeros_like(x), torch.ones(8)))


def test_half_uses_same_radius_baseline_and_actual_frame_ids():
    profiles = np.ones((1000, 3, 36)) * 30
    bad = np.zeros((1000, 6), int)
    profiles[:399, 0, 7] = 100
    profiles[399:499, 0, 7] = 20
    profiles[499, 0, 7] = 10
    profiles[500, 0, 7] = 9
    bad[[15, 526], 0] = 1
    row = d.onset(5, profiles, bad)
    assert row["G_half_x7"] == 501 and row["G_half_x6"] is None
    assert row["G_nonpositive_ne"] == 527 and row["G_closed_below_5"] is None
    profiles[399:499, 0, 6] = 0
    with pytest.raises(ValueError):
        d.relative(profiles[:, 0])


def test_edges_measure_changes_across_and_within_the_actual_pairs():
    a = np.broadcast_to(np.array([1, 1, 2, 2, 3, 3, 4, 4])[None, :, None, None], (2, 8, 24, 16))
    assert d.edge_rms(a) == [0, 1]
    assert d.edge_rms(a + np.arange(2)[:, None, None, None]) == [0, 1]
    assert d.edge_rms(np.arange(8)[None, :, None, None]) == [1, 1]
    assert d.edge_rms(np.array([0, 1, 1, 2, 2, 3, 3, 4])[None, :, None, None]) == [1, 0]
    with pytest.raises(ValueError):
        d.edge_rms(a[:, 1:])


def test_temperature_agrees_with_native_and_rejects_nonpositive_density():
    a = np.random.default_rng(42).uniform(1, 3, (5, 9, 6, 24))
    native = moment9.diagnostics(a, np.zeros_like(a[:, 0]), np.zeros_like(a[0, 0]))
    np.testing.assert_allclose(d.temperature(a), native["Te"])
    a[0, 0, 1, 2] = 0
    with pytest.raises(ValueError):
        d.temperature(a)


def test_census_checks_parity_only_after_both_even_and_odd_minima_are_eligible():
    q = np.ones((4, 5, 100, 36))
    q[:, 3:] = 0
    q[:, 1, :, 22:24] = 0.2
    for k in range(4):
        q[k, 0, :, k + 6] = -1
    q[-1, 0, :, :6] = 30
    groups = {name: q for name in ("dense", "matched", "Gkeyll matched", "Gkeyll archive")}
    cases = [{w: {"12": [0, 0, [[i]] * 4]} for w in "BMG"} | {"p": 5} for i in (-1, 1, 1, -1)]
    atlas = {"cases": cases, "dense": {"cases": cases}}
    row = list(d.census(groups, atlas))[1]
    assert (row["depleted"], row["even_min"]) == (3, 2)
    assert row["also_inward"] == 1 and row["inward_total"] == 2
    assert row["even_min_others"] == 0 and row["MW_5"] == 3
