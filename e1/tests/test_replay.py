import numpy as np
import pytest
import torch
from test_fit import panels  # noqa: F401

from forecast.exports import digest
from forecast.h4 import PARENT_REVISION
from forecast.model import AxialT
from forecast.replay import FULL, SCALE_PIN, STEPS, Replay
from forecast.training import contract


def test_replay_boundaries_and_support(panels, tmp_path):  # noqa: F811
    train, valid = panels
    model = AxialT(grid=(2, 2, 2), width=12, heads=3, depth=1)
    replay = Replay(model, train, valid)
    settings = {
        "horizon": 1,
        "batch": 4,
        "scales": SCALE_PIN,
        "select_at": FULL,
        "validation_markers": [r.marker_sha256 for r in valid.runs],
    }
    identity = contract(model, train.scales, revision=PARENT_REVISION, settings=settings)
    path = tmp_path / "replay.pt"
    torch.save({"step": 25000, "identity": identity, "model": model.state_dict()}, path)
    expected = valid.four_scores(model, full=False, bf16=False)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    with pytest.raises(ValueError, match="checksum"):
        replay.restore(path, "bad", 25000)
    with pytest.raises(ValueError, match="Wrong step"):
        replay.restore(path, digest(path), 500)
    replay.restore(path, digest(path), 25000)
    assert len(STEPS) == 50 and len(FULL) == 6
    monitor = replay.measure(25000, full=False, bf16=False)
    assert monitor["valid"] == expected
    assert monitor["train"]["origins"] == 32 * 4
    assert monitor["valid"]["origins"] == 16 * 4
    with pytest.raises(ValueError, match="support"):
        replay.measure(500, full=True, bf16=False)
    full = replay.measure(25000, full=True, bf16=False)
    assert set(full) == {"valid"}
    assert full["valid"]["origins"] == sum(map(len, valid.four))
    assert np.mean(np.asarray(full["valid"]["by_run"])[:, 3, :]) == pytest.approx(
        full["valid"]["lead_mse"][3]
    )
    assert not model.training and all(p.grad is None for p in model.parameters())
