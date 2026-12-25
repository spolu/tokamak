import numpy as np
import pytest
from results.E5 import estimate

from forecast import e5, e5_probe, startup


def test_weighted_probe_requires_blackwell_pair_and_preserves_original_device_scope():
    rtx = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    h100 = "NVIDIA H100 80GB HBM3"
    assert e5_probe.matches_device("weighted", rtx, 2, (12, 0))
    assert not e5_probe.matches_device("weighted", rtx, 1, (12, 0))
    assert not e5_probe.matches_device("weighted", rtx, 2, (9, 0))
    assert not e5_probe.matches_device("weighted", rtx.replace("6000", "4500"), 2, (12, 0))
    assert not e5_probe.matches_device("weighted", h100, 2, (9, 0))
    for run in ("rmse", "mae", "relative", *e5.RUNS):
        assert e5_probe.matches_device(run, h100, 2, (9, 0))
        assert not e5_probe.matches_device(run, rtx, 2, (12, 0))


def test_train32_probe_projection_uses_concurrent_rates_and_bills_idle_siblings():
    rates = estimate.measured()
    assert rates["xl"].train == pytest.approx(60.64194)
    assert rates["xl"].score == pytest.approx(153.99176)
    assert rates["xl"].checkpoint == pytest.approx(4.96809)
    assert rates["xxl"].train == pytest.approx(62.36477)
    node = estimate.project(estimate.TRAIN_FRAMES, rates)
    assert node.elapsed == node.lanes["xl-3.2m"][1] == pytest.approx(19.53046)
    assert node.compute_eur == pytest.approx(494.72, abs=0.01)
    assert node.idle_tail == pytest.approx(51.62, abs=0.01)


def test_probe_reconstructs_serial_draws_and_preserves_history_boundaries():
    sizes = [38, 40, 35]
    rng = np.random.default_rng(17)
    batch = ([0, 1, 2, 1], [1, 2, 3, 39])
    for _ in range(50):
        for world in (1, 2, 4):
            rows = []
            for rank in range(world):
                ids, t = e5_probe.partition(batch, world, rank)
                if world != 1:
                    run = "xl-1.6m" if world == 2 else "xxl-1.6m"
                    sl = e5.rank_slice(run, rank)
                    assert (ids, t) == (batch[0][sl], batch[1][sl])
                pos, null = e5_probe.offsets(sizes, ids, t, 1)
                for i, (run, target) in enumerate(zip(ids, t, strict=True)):
                    start = sum(sizes[:run])
                    assert pos[i, -1] == start + target
                    assert pos[i].min() >= start and pos[i].max() < start + sizes[run]
                    assert null[i].sum() == max(4 - target, 0)
                    assert pos[i, :4][~null[i]].tolist() == list(
                        range(start + max(0, target - 4), start + target)
                    )
                rows.append([ids, t])
            np.testing.assert_array_equal(np.concatenate(rows, axis=1), batch)
        batch = startup.draw(rng, sizes)


def test_probe_rejects_partial_windows_and_nonmatching_world():
    np.testing.assert_array_equal(e5_probe.offsets([50, 40], [1], [36], 4)[0], [np.arange(82, 90)])
    for t in (0, 37, 40):
        with pytest.raises(ValueError):
            e5_probe.offsets([50, 40], [1], [t], 4)
    for world, rank in ((8, 0), (3, 1), (2, 2), (1, -1)):
        with pytest.raises(ValueError):
            e5_probe.partition(([0] * 4, [1] * 4), world, rank)
