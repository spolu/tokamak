"""Original starts and paired density probes at fixed velocity and temperature."""

import numpy as np

from gyrofluid import inputs
from gyrofluid.buffer import run
from gyrofluid.inner import audit, static
from gyrofluid.positive.oracle import positive
from gyrofluid.spatial.score import require

OFFSET = 36 * 16 * 20 * 8
SHAPE = (2, 36, 16, 24, 8, 6)
EPS = 1e-10


def decode(raw):
    return np.frombuffer(raw, "<f8", offset=OFFSET).reshape(SHAPE)


def perturb(a, k, scale, sign):
    require((k, scale, sign) in run.PROBES.values() and a.shape == SHAPE, "probe")
    y = np.arange(24) + 0.5
    change = (
        (1 if sign == "plus" else -1) * (EPS / scale) * np.sqrt(2) * np.cos(2 * np.pi * k * y / 24)
    )
    result = a.copy()
    b = result[:, :11]
    original = a[:, :11, ..., 0]
    b[..., 0] += change[:, None]
    b[..., 1:] *= (b[..., 0] / original)[..., None]
    return result


def inspect(a, b, k, scale, sign):
    require(a.shape == b.shape == SHAPE and np.isfinite(b).all(), "probe layout")
    np.testing.assert_array_equal(a[:, 11:], b[:, 11:])
    require(positive(b).all() and positive(static.E @ b).all(), "probe positivity")
    dn = b[..., 0] - a[..., 0]
    require(abs(dn[0] - dn[1]).max() < 1.0e-15, "probe charge")
    error = abs(b[..., 1:] / b[..., 0, None] - a[..., 1:] / a[..., 0, None]).max()
    require(error < 2.0e-13, "probe specific moments")
    coef = np.fft.rfft(dn[:, :11], axis=3, norm="forward")
    expected = np.zeros_like(coef)
    expected[:, :, :, k, :] = (
        (1 if sign == "plus" else -1) * EPS / scale * np.exp(1j * np.pi * k / 24) / np.sqrt(2)
    )
    require(abs(coef - expected).max() < 5.0e-16, "probe spectral support or phase")
    rms = np.sqrt((dn[:, :11] ** 2).mean())
    require(abs(rms / (EPS / scale) - 1) < 1.0e-5, "seed RMS")
    return {
        "rms": rms,
        "charge": abs(dn[0] - dn[1]).max(),
        "specific": error,
        "max_mode_error": abs(coef - expected).max(),
    }


def prepare(root, prior, inner):
    inputs.guard(root, prior, inner)
    _, data, receipts = audit.archive(root, prior, inner)
    require(len(receipts) == 12 and all(v["exit"] == 3 for v in receipts.values()), "prior panel")
    for start, key in run.PROBES.items():
        src, _, t = run.paths((start[0], "cold", 0))
        mat, _, clock = run.paths(start)
        base = data[str(src)]
        a = decode(base)
        b = perturb(a, *key)
        inspect(a, b, *key)
        data[str(mat)] = base[:OFFSET] + b.astype("<f8", copy=False).tobytes()
        data[str(clock)] = b"".join(data[str(t)].splitlines(keepends=True)[:4])
        run.clocks(start, data[str(clock)])
    require(set(data) == {str(p) for start in run.STARTS for p in run.paths(start)}, "inputs")
    return data
