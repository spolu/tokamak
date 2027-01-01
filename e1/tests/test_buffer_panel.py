"""No enrollment or wave-direction changes on the matched B/P panel."""

import numpy as np
import pytest
from test_inner_kernel import exe  # noqa: F401

from gyrofluid.buffer import panel, run, static
from gyrofluid.geometric.reference import HATS
from gyrofluid.inner import static as cells
from gyrofluid.inner.run import STARTS


def test_roster():
    assert len(run.MAIN) == 8 and len(run.PAIRS) == 24
    assert len(set(map(run.name, run.PANEL))) == 32
    assert len({p for j in run.PANEL for p in run.paths(j)}) == 42
    assert sum((run.last(j) - j[2]) * j[-1] for j in run.PANEL) == 258000
    assert set(run.MAIN) == {(*start, "B", s) for start in STARTS for s in (1000, 2000)}
    for sid, k in (("00194", 11), ("00222", 7)):
        assert {(*run.PROBES[j[:3]], j[-1]) for j in run.PAIRS if j[0] == sid} == {
            (mode, scale, sign, sub)
            for mode in (4, k)
            for scale, sub in ((1, 1000), (2, 1000), (1, 2000))
            for sign in ("plus", "minus")
        }


@pytest.mark.parametrize("k", [4, 7, 11])
def test_probe(k):
    a = np.ones(panel.SHAPE)
    a[1, ..., 0] = 1.01
    a[..., 1] = 0.02
    a[..., 2] = 2.0
    positive = panel.perturb(a, k, 1, "plus")
    half = panel.perturb(a, k, 2, "minus")
    panel.inspect(a, positive, k, 1, "plus")
    panel.inspect(a, half, k, 2, "minus")
    np.testing.assert_allclose(positive - a, 2 * (a - half), atol=2e-15, rtol=0.0)
    with pytest.raises(ValueError):
        panel.inspect(a, positive, k, 1, "minus")
    with pytest.raises(ValueError):
        panel.inspect(a, positive, k, 2, "plus")
    positive[0, 0, 0, 0, 0, 0] += 0.001
    with pytest.raises(ValueError):
        panel.inspect(a, positive, k, 1, "plus")


def test_clocks():
    start = next(iter(run.PROBES))
    good = b"0\n2e-6\n4e-6\n6e-6\n"
    assert run.clocks(start, good) == [0, 2e-6, 4e-6, 6e-6]
    for b in (good + b"8e-6\n", good[2:], good.replace(b"4e-6", b"nan")):
        with pytest.raises(ValueError):
            run.clocks(start, b)
    with pytest.raises(ValueError):
        run.last(("00194", "k1_1_plus", 0))


def test_buffer_against_analytic_map(exe):  # noqa: F811 — shared pytest fixture
    rng = np.random.default_rng(2027)
    a = np.tile([1.5, 0.04, 4.0, 1.0], (128, 2, 8, 1))
    a += rng.uniform(-0.05, 0.05, a.shape)
    a[1::4, 1, 0, 0] = -0.0001
    a[2::4, 0, 3, 2] = 0.87
    a[3::4, 0, 4, 3] = -0.2
    raw = HATS @ a
    w = rng.uniform(1, 1.15, (128, 4))[:, [0, 1, 0, 1, 2, 3, 2, 3]]
    for i, (before, j, (r, after)) in enumerate(
        zip(raw, w, cells.evaluate(exe, raw, w, 2), strict=True)
    ):
        err, line, charge = static.check(before, after, j)
        assert err < 1.0e-11 and max(line, charge) < 1.0e-12
        assert r[0] == int(i % 4 != 0)
