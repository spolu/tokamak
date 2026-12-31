import json
from unittest.mock import patch

import pytest
import torch

import m_overlap as m
import m_patch
from forecast import e5_probe, e5_run, model, patches, training
from forecast.realizability import Realizability


def test_fixed_pairs():
    with pytest.raises(ValueError):
        m.Panel((m.C, m.D))
    for names in (m.CE, m.DF):
        panel = m.Panel(names)
        assert list(panel.RUNS) == list(names)
        assert sum(panel.DEVICES.values(), ()) == tuple(range(8))
        for name in names:
            h = panel.schedule(name)
            assert h == m_patch.schedule("m222")
            assert len(list(range(h.batch))) == 8
            assert [i for rank in range(4) for i in range(8)[panel.rank_slice(name, rank)]] == list(
                range(8)
            )
            with pytest.raises(ValueError):
                panel.rank_slice(name, 4)
            net = panel.build(name)
            assert sum(p.numel() for p in net.parameters()) == m.PARAMETERS[name]
            assert net.patch == (2, 2, 2) and net.tokens == m.grid(name)
            assert net.stripe_diagnostics and net.encoder.out_features == 192
            assert (m.policy(name)["penalty"] is not None) == (name in (m.D, m.E))


def test_identical_initializations():
    with torch.random.fork_rng(devices=[]):

        def weights(name):
            torch.manual_seed(17)
            net = m.build(name) if name in m.RUNS else m_patch.build("m222")
            return net.state_dict()

        for a, b in [(m.C, m.E), (m.D, "m222")]:
            x, y = weights(a), weights(b)
            assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)


@pytest.mark.parametrize("name", m.RUNS)
def test_bind_rank(name, tmp_path):
    scales = {"markers": ["test"] * 220}
    for k, n in [("fields", 9), ("geometry", 11), ("controls", 3)]:
        scales[k] = {"mean": [0] * n, "std": [1] * n, "constant": [False] * n}
    path = tmp_path / "scales.json"
    path.write_text(json.dumps(scales))
    panel = m.Panel(m.CE if name in m.CE else m.DF)
    with (
        patch.object(e5_run, "e5", e5_run.e5),
        patch.object(e5_probe, "e5", e5_probe.e5),
        patch.object(e5_run, "rollout_loss", model.rollout_loss),
        patch.object(e5_probe, "rollout_loss", model.rollout_loss),
        patch.object(training, "rollout_loss", model.rollout_loss),
    ):
        panel.bind(name, scales_path=path)
        assert e5_probe.e5 is e5_run.e5 is panel
        assert e5_probe.rollout_loss is training.rollout_loss is e5_run.rollout_loss
        assert panel.OVERLAP_POLICY == m.policy(name)
        assert len(list(e5_run.artifacts(name))) == 958
        if name in (m.D, m.E):
            assert isinstance(e5_run.rollout_loss, Realizability)
        else:
            assert e5_run.rollout_loss is model.rollout_loss
        with pytest.raises(ValueError):
            panel.schedule(next(k for k in panel.RUNS if k != name))
        with pytest.raises(ValueError):
            panel.bind(name, scales_path=path)


def test_pair_disagreement_uses_only_shared_radii():
    data = torch.zeros(1, 9, 68, 24, 16)
    data[:, :, 1::2] = 2
    data[:, :, 0] = 10
    data[:, :, 21:23] = 35
    data[:, :, -1] = -9
    packed = patches.patchify(data)
    rms = m.disagreement(None, (), packed)
    assert rms.shape == (1, 9, 32) and torch.all(rms == 2)
