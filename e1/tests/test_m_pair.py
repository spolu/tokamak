import math

import pytest
import torch

import m_pair
import m_patch
from forecast import e5_probe, e5_run, model, training


def test_disjoint_concurrent_pair_followed_by_full_node():
    p = m_pair.Panel()
    assert tuple(k for group in p.groups for k in group) == m_patch.LADDER
    for group in p.groups:
        assert [x for run in group for x in p.DEVICES[run]] == list(range(8))
    assert p.DEVICES["m222"] == tuple(range(4)) and p.DEVICES["m122"] == tuple(range(4, 8))
    assert p.DEVICES["m112"] == tuple(range(8))


@pytest.mark.parametrize("run", m_patch.LADDER)
def test_global_batch_and_binding(run, monkeypatch):
    p = m_pair.Panel()
    assert p.schedule(run) == m_patch.schedule(run)
    n = len(p.DEVICES[run])
    draw = (list(range(8)), list(range(1, 9)))
    pieces = []
    for rank in range(n):
        sl = p.rank_slice(run, rank)
        pair = e5_probe.partition(draw, n, rank, 8)
        assert pair == (draw[0][sl], draw[1][sl])
        pieces.append(pair)
    assert torch.cat([torch.tensor(q) for q in pieces], dim=1).tolist() == list(draw)
    for bad in (n, -1, True):
        with pytest.raises(ValueError):
            p.rank_slice(run, bad)
    with pytest.raises(ValueError):
        p.rank_slice("m111", 0)
    for module in (e5_probe, e5_run):
        monkeypatch.setattr(module, "e5", module.e5)
    p.bind(run)
    assert e5_run.e5 is e5_probe.e5 is p
    assert (not p.SEQUENTIAL) == (n == 4)
    assert (
        e5_run.rollout_loss is e5_probe.rollout_loss is training.rollout_loss is model.rollout_loss
    )
    assert len(list(e5_run.artifacts(run))) == 958
    with pytest.raises(ValueError):
        p.bind(run)


def test_separate_stage_budget():
    t = {"m222": 8, "m122": 9, "m112": 7}
    assert m_pair.budget(t) == (11, 7.75)
    assert m_pair.budget(t | {"m222": 10}) == (12, 7.75)
    for bad in (0, -1, math.inf, math.nan):
        with pytest.raises(ValueError):
            m_pair.budget(t | {"m222": bad})
    with pytest.raises(ValueError):
        m_pair.budget({"m222": 8})
