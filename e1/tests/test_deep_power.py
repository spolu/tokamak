import csv
from pathlib import Path

import numpy as np
import pytest
import torch
from results.E5.deep.power import exposure, probe


def test_history_padding_and_exclusion_of_target():
    x = torch.arange(5, 12, dtype=torch.float32)
    assert probe.history(x, 0).tolist() == [0, 0, 0, 5]
    assert probe.history(x, 1).tolist() == [0, 0, 5, 6]
    assert probe.history(x, 2).tolist() == [0, 5, 6, 7]
    h = probe.history(x, 4)
    assert h.tolist() == [6, 7, 8, 9]
    x[:] = -1
    assert h.tolist() == [6, 7, 8, 9]
    with pytest.raises(ValueError):
        probe.history(x, -1)


def test_remix_preserves_run_and_untouched_target_stream():
    seq = np.zeros((100, 2, 4), dtype=np.int64)
    seq[:, 0] = np.arange(100)[:, None]
    seq[:, 1] = 400
    ids, targets = exposure.remix(seq, np.random.default_rng(42))
    np.testing.assert_array_equal(ids, seq[:, 0].reshape(-1))
    assert np.all(seq[:, 1] == 400)
    assert ((targets >= 1) & (targets <= 50)).sum() == 20
    assert (targets == 400).sum() == 380
    base, mix = exposure.proposal([501, 1001], 50, 0.05)
    np.testing.assert_allclose(base, [0.1, 0.05])
    np.testing.assert_allclose(mix, [0.145, 0.0975])
    with pytest.raises(ValueError):
        exposure.proposal([50, 51], 50, 0.05)


def test_published_power_panel_and_draw_census():
    def read(key):
        with (Path(probe.__file__).parent / f"{key}.csv").open() as f:
            return list(csv.DictReader(f))

    def step(rows):
        by = {(r["run"], int(r.get("origin", 0)), float(r["power_MW"])): r for r in rows}
        assert len(by) == len(rows)
        return np.array(
            [[float(by[c.sid, 0, p]["dK_i"]) for p in probe.POWERS] for c in probe.CASES]
        )

    ref = read("gkeyll")
    assert len(ref) == 16 and max(float(r["G0_max_std_diff"]) for r in ref) < 2e-13
    base = step(ref)
    for name in probe.MODELS:
        rows = read(name)
        assert len(rows) == 128
        assert all(float(r["rms_vs_1MW"]) == 0 for r in rows if float(r["power_MW"]) == 1)
        values = step(rows)
        assert np.all(np.diff(values, axis=1) > 0)
        assert np.all(values[:, 2] - values[:, 0] < base[:, 2] - base[:, 0])
        if name == "deep":
            assert np.all(values[:, 3] - values[:, 2] > base[:, 3] - base[:, 2])
    remix = {
        (r["sampler"], r["first"], r["last"]): r for r in read("remix") if r["budget"] == "3200000"
    }
    assert int(remix["original", "1", "50"]["draws"]) == 200729
    assert int(remix["dry_run_5pct", "1", "50"]["draws"]) == 350739
    assert int(remix["dry_run_5pct", "1", "1047"]["unique"]) == 180783
