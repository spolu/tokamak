import numpy as np

from gyrofluid.spatial import drive, edge, radial


def test_edge():
    m = np.random.default_rng(42).normal(size=(36, 16))
    h = np.sqrt(3) * edge.edge(m)
    np.testing.assert_allclose(m[1] + h[1], m[2])
    np.testing.assert_allclose(m[0] + h[0], m[1] - h[1])
    assert not h[2:].any()
    f = radial.estimate(m)
    np.testing.assert_allclose(f["central"][0], (m[1] - m[0]) / (2 * np.sqrt(3)))
    assert not f["minmod"][0].any()
    assert len(list(edge.snapshots("00222", 48))) == 6


def test_nonuniform_conservation():
    rng = np.random.default_rng(75)
    for n in (24, 48):
        g = rng.uniform(0.1, 2, size=(20, 36, 16))
        f = rng.normal(size=(3, 36, n, 16, 8))
        r = drive.divergence(g, f)
        np.testing.assert_allclose((r * g[0, :, None, :]).sum(axis=(1, 2, 3)), 0, atol=2e-10)
        v = drive.electric(g, f[0])
        np.testing.assert_allclose(v.mean(axis=2), 0, atol=5.0e-13)


def test_basis():
    for k, j in enumerate((1, 2, 4)):
        slope = 2.0 * (np.arange(8) & j) / j - 1.0
        for bit in (1, 2, 4):
            a, b = drive.faces(slope, bit)
            np.testing.assert_allclose(
                [a, b], [-np.sqrt(3), np.sqrt(3)] if bit == j else [0.0, 0.0]
            )
