import numpy as np
import pytest

from forecast import e5, e5_probe, startup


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
