"""Check the E4b/E5 comparison against the same validation pairs and archived windows."""

import numpy as np
import pytest
from results.E4b import triangularity as tri


def test_matched_time_blocks_and_window_scores():
    blocks, summary = tri.compare()
    assert blocks.shape == (3, 3, 8, 2, 5)
    assert np.all(blocks[0, 0, :, 1, 1:3] < blocks[0, 0, :, 0, 1:3])
    assert np.all(blocks[1:, 2] > 0.5)
    np.testing.assert_allclose(
        np.median(blocks[:, 1, :, 1, -1], axis=1), [1.458, 1.002, 0.981], atol=0.001
    )

    saved = list(tri.load(tri.HERE, "triangularity"))
    assert len(saved) == len(summary) == 18
    for row, expected in zip(saved, summary, strict=True):
        for k, v in expected.items():
            if isinstance(v, str):
                assert row[k] == v
            else:
                assert float(row[k]) == pytest.approx(v, rel=1e-8)
    cold = [r for r in summary if r["window"] == "tail"]
    assert [r["at_least_half"] for r in cold] == [7, 1, 7, 8, 8, 8]
    assert [r["inward"] for r in cold] == [1, 7, 0, 0, 0, 0]
    assert [r["overshoot"] for r in cold if r["delta"] == "positive"] == [0, 7, 7]


def test_pairs_do_not_depend_on_file_order_or_tolerate_missing_sign():
    runs = [
        r
        for r in tri.load(tri.E5, "profiles")
        if r["window"] == "tail" and r["metric"] == "ne" and r["site"] == "separatrix"
    ]
    assert tri.pairs(runs) == tri.pairs(reversed(runs))
    with pytest.raises(ValueError, match="complete"):
        tri.pairs(runs[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        tri.pairs([*runs, dict(runs[0], run="duplicate")])
