import json
from unittest.mock import patch

import pytest
import torch

import m_overlap as m
import m_patch
from forecast import e5_probe, e5_run, model, patches, training
from forecast.realizability import Realizability

PAIRS = (m.CE, m.DF, m.WEIGHT_PAIR)


def test_fixed_pairs():
    assert m.RUNS == (m.C, m.D, m.E, m.FCN3)
    assert m.WEIGHT_PAIR == ("mr-010", "mr-030")
    assert m.WEIGHTS == {"mr-010": 0.1, "mr-030": 0.3}
    with pytest.raises(ValueError):
        m.Panel((m.C, m.D))
    with pytest.raises(ValueError):
        m.Panel(m.WEIGHT_PAIR[::-1])
    for names in PAIRS:
        panel = m.Panel(names)
        assert list(panel.RUNS) == list(names)
        assert sum(panel.DEVICES.values(), ()) == tuple(range(8))
        for name in names:
            h = panel.schedule(name)
            assert h == m_patch.schedule("m222")
            assert h.batch == 8 and h.seed == 17 and h.horizon == 1 and h.startup_mix
            assert len(panel.DEVICES[name]) == 4
            assert [i for rank in range(4) for i in range(8)[panel.rank_slice(name, rank)]] == list(
                range(8)
            )
            with pytest.raises(ValueError):
                panel.rank_slice(name, 4)
            net = panel.build(name)
            assert (
                sum(p.numel() for p in net.parameters())
                == panel.PARAMETERS[name]
                == m.PARAMETERS[name]
            )
            assert net.patch == panel.PATCHES[name] == (2, 2, 2) and net.tokens == m.grid(name)
            assert net.stripe_diagnostics and net.encoder.out_features == 192
            if name in m.WEIGHT_PAIR:
                assert m.grid(name) == m.grid(m.D)
                assert m.policy(name) == {
                    "codec": m.policy(m.D)["codec"],
                    "penalty": Realizability.policy() | {"weight": m.WEIGHTS[name]},
                }
            else:
                assert (m.policy(name)["penalty"] is not None) == (name in (m.D, m.E))


def test_identical_initializations():
    with torch.random.fork_rng(devices=[]):

        def weights(name):
            torch.manual_seed(17)
            net = m_patch.build(name) if name == "m222" else m.build(name)
            return net.state_dict()

        for reference, names in [(m.C, (m.E,)), ("m222", (m.D, *m.WEIGHT_PAIR))]:
            x = weights(reference)
            for name in names:
                y = weights(name)
                assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)


@pytest.mark.parametrize("pair,name", [(pair, name) for pair in PAIRS for name in pair])
def test_bind_rank(pair, name, tmp_path):
    scales = {"markers": ["test"] * 220}
    for k, n in [("fields", 9), ("geometry", 11), ("controls", 3)]:
        scales[k] = {"mean": [0] * n, "std": [1] * n, "constant": [False] * n}
    path = tmp_path / "scales.json"
    path.write_text(json.dumps(scales))
    panel = m.Panel(pair)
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
        artifacts = list(e5_run.artifacts(name))
        assert len(artifacts) == len(set(artifacts)) == 958
        if name in (m.D, m.E, *m.WEIGHT_PAIR):
            assert panel.OBJECTIVE == panel.LOSSES[name] == "mse+realizability"
            assert isinstance(e5_run.rollout_loss, Realizability)
            assert e5_run.rollout_loss.policy() == m.policy(name)["penalty"]
            assert e5_run.rollout_loss.weight == m.WEIGHTS.get(name, 1.0)
        else:
            assert panel.OBJECTIVE == panel.LOSSES[name] == "mse"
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
