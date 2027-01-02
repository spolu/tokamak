"""Decode only committed 3-stage records. No interpolation or rejected contribution."""

import re

import numpy as np

from gyrofluid import inputs, start
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import require

LABELS = (
    "state",
    "rhs",
    "collisionless",
    "wall",
    "first",
    "second",
    "y_face",
    "z_face",
    "x_volume",
    "y_volume",
    "z_volume",
    "central",
    "jump",
    "mean_speed",
    "background",
    "product",
    "j_state",
    "j_rhs",
    "j_first",
    "j_jump",
    "j_mean_speed",
    "j_background",
)
PHYSICAL = 16
JINDEX = [0, 1, 4, 12, 13, 14]
BASIS = cases._basis()
DTYPE = np.dtype([("mode", "<c16", (2, 2, 16, 22, 8)), ("test", "<f8", (2, 4))])
SPECIES = ("electron", "ion", "charge")
SIGNS = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 1.0]])


def marker(log, name, width):
    found = re.findall("^OBS_" + name + r" (.+)$", log, re.MULTILINE)
    require(len(found) == 1 and len(found[0].split()) == width, "missing observer marker")
    return found[0].split()


def interval(path, log, steps, times):
    inputs.guard(path)
    n, calls, r2, r3 = map(int, marker(log, "END", 4))
    first, t0, before = marker(log, "ARM", 3)
    first = int(first)
    before = int(before)
    require(
        0 < n <= 1536
        and first + n - 1 == len(steps)
        and first > 1
        and float(t0) == times[0] == steps[first - 2, 1]
        and times[1] == steps[-1, 1],
        "wrong interval",
    )
    require(
        steps[first - 2, 4] == 5
        and steps[first - 3, 4] == 4
        and (steps[first - 1 : -1, 4] == 5).all()
        and steps[-1, 4] == 6,
        "wrong triggers",
    )
    (total,) = re.findall(r"^Number of forward-Euler calls (\d+)$", log, re.MULTILINE)
    require(
        int(total) == before + calls and calls == 3 * n + 2 * r2 + 3 * r3 and min(r2, r3) >= 0,
        "uncounted attempts",
    )
    raw = np.loadtxt(path / "accepted.txt", ndmin=2, comments=None)
    require(
        raw.shape == (n, 15)
        and np.isfinite(raw).all()
        and (raw[:, :4] == np.floor(raw[:, :4])).all(),
        "clock table",
    )
    require(np.array_equal(raw[:, [0, 4, 5]], steps[first - 1 :, :3]), "unmatched time")
    counts = raw[:, 1:4].astype(np.int64)
    require(
        list(counts[-1]) == [calls, r2, r3]
        and (np.diff(counts, axis=0, prepend=np.zeros((1, 3))) >= 0).all()
        and np.array_equal(counts @ np.array([1, -2, -3]), 3 * np.arange(1, n + 1)),
        "rejected update",
    )
    records = raw[:, 6:].reshape(n, 3, 3)
    left = steps[first - 2 : -1, 1]
    dt = raw[:, 5]
    np.testing.assert_allclose(
        records[:, :, 0], left[:, None] + dt[:, None] * [0, 1, 0.5], rtol=0.0, atol=1.0e-19
    )
    np.testing.assert_array_equal(records[:, :, 2], np.broadcast_to(dt[:, None], (n, 3)))
    np.testing.assert_array_equal(records[:, 1:, 1], np.broadcast_to(dt[:, None], (n, 2)))
    require(
        (dt > 0).all() and (records[:, 0, 1] >= dt).all(), "accepted larger step than requested"
    )
    blocks = [
        (int(i), int(j)) for i, j in re.findall(r"^OBS_BLOCK (\d+) (\d+)$", log, re.MULTILINE)
    ]
    require(blocks == [(i, int(counts[i - 1, 0])) for i in range(32, n + 1, 32)], "block trace")
    return (
        np.r_[left, times[-1]],
        dt,
        {
            "first_step": first,
            "last_step": len(steps),
            "updates": n,
            "calls": calls,
            "discard_two": r2,
            "discard_three": r3,
            "dt_min_ns": dt.min() * 1e9,
            "dt_max_ns": dt.max() * 1e9,
        },
    )


def read_blocks(path, n):
    inputs.guard(path)
    require(
        DTYPE.itemsize == 180288
        and sorted(p.name for p in path.glob("block*.f64"))
        == [f"block{i:02}.f64" for i in range((n + 31) // 32)],
        "unexpected set of stage blocks",
    )
    for i in range(0, n, 32):
        file = path / f"block{i // 32:02}.f64"
        inputs.guard(file)
        size = min(32, n - i)
        require(file.stat().st_size == 3 * size * DTYPE.itemsize, "truncated stage block")
        v = np.fromfile(file, DTYPE).reshape(size, 3)
        data = v["mode"]
        errors = v["test"]
        require(
            np.isfinite(data).all() and np.isfinite(errors).all() and (errors >= 0).all(),
            "bad stage data",
        )
        yield i, data, errors


def harmonic(a, axis):
    diff = a - np.take(a, [0], axis=axis)
    return np.sqrt(2) * np.take(np.fft.rfft(diff, axis=axis, norm="forward"), 11, axis=axis)


def read_origin(path, jac, log):
    inputs.guard(path)
    scales = re.findall(r"^OBS_SCALE (\d) (\S+) (\S+) (\S+)$", log, re.MULTILINE)
    require([r[0] for r in scales] == ["0", "1"], "species order")
    for i, (_, mass, dv, dmu) in enumerate(scales):
        m, v, w = map(float, (mass, dv, dmu))
        require(0 < m < 1.0e-24 and v > 0 and w > 0, "velocity measure")
        factor = np.pi * v * w / (np.sqrt(8) * m * start.N0)
        raw = np.fromfile(path / f"origin{i}.f64", "<f8").reshape(2, 16, 24, 22, 8)
        sites = np.fromfile(path / f"sites{i}.f64", "<f8").reshape(96, 24, 4, 24)
        require(np.isfinite(sites).all() and np.isfinite(raw).all(), "bad witness")
        np.testing.assert_allclose(
            (raw[..., JINDEX, :] @ BASIS) * jac[..., None, :],
            raw[..., 16:, :] @ BASIS,
            rtol=1e-10,
            atol=1e-9,
        )
        yield i, raw, sites, factor


def split(sites):
    speed, jump, center, observed = sites.transpose(2, 0, 1, 3)
    require(speed.min() >= 0, "negative absolute speed")
    u = speed.mean(1, keepdims=True)
    d = jump.mean(1, keepdims=True)
    return np.stack(
        (observed, center, speed * jump, u * jump, (speed - u) * d, (speed - u) * (jump - d)),
        axis=-1,
    )


def surface(q, *, separate=False):
    """Use 2 × 2 × 2 × 3 tangential quadrature, optionally retaining each velocity cell."""
    require(q.shape == (96, 24, 24, 6), "witness shape")
    # y, z, magnetic moment, parallel velocity. Triplets index parallel velocity.
    values = (q if separate else q.sum(0)).reshape(-1, 24, 2, 2, 2, 3, 6)
    # Map to a right trace in x0 and a left trace in x1.
    weights = np.array([5, 8, 5]) / 36
    reduced = np.einsum("ciabmvq,v->ciabq", values, weights)
    rates = []
    for side in (1, -1):
        trace = cases._basis(1)[:, np.array([0, 4, 2, 6]) + int(side == 1)]
        modal = np.einsum("mt,citq->ciqm", trace, reduced.reshape(-1, 24, 4, 6))
        rates.append(-side * np.sqrt(2) * modal / start.STEP[0])
    return np.stack(rates, axis=1) if separate else np.stack(rates)[:, 0]


def witness(path, log, jac, first, tables):
    for i, raw, sites, factor in read_origin(path, jac, log):
        direct = split(sites)
        lift = surface(direct) * factor
        pieces = surface(direct, separate=True) * factor
        extracted = harmonic(raw, 2)
        np.testing.assert_allclose(extracted, first[i], rtol=1.0e-7, atol=2.0e-8)
        expected = (
            raw[:, 8, :, [4, 11, 12, 13, 14, 15], :].transpose(1, 2, 0, 3)
            @ BASIS
            * jac[:, 8, :, None, :]
        )
        for k, name in enumerate(
            ("first", "central", "jump", "mean_speed", "background", "product")
        ):
            h = lift[:, :, k] @ BASIS
            truth = expected[:, :, k]
            err = np.linalg.norm(h - truth) / np.linalg.norm(truth)
            # Very small products of fluctuations can suffer cancellation.
            mode = harmonic(h / jac[:, 8], 1)
            n = first[i, :, 8, 0] @ BASIS
            j = jac[:, 8].mean(1)
            value = 2.0e-6 * np.vdot(j * n, mode).real / np.vdot(j * n, n).real
            part = harmonic((pieces[:, :, :, k] @ BASIS) / jac[:, 8], 2)
            contribution = (
                2e-6 * np.einsum("xl,cxl->c", (j * n).conj(), part).real / np.vdot(j * n, n).real
            )
            tables["velocity"].append(
                {
                    "species": SPECIES[i],
                    "term": name,
                    "positive_us": contribution[contribution > 0].sum(),
                    "negative_us": contribution[contribution < 0].sum(),
                    "positive_cells": np.count_nonzero(contribution > 0),
                    "negative_cells": np.count_nonzero(contribution < 0),
                    "net_us": contribution.sum(),
                    "gap_us": contribution.sum() - value,
                }
            )
            tables["witness"].append(
                {
                    "species": SPECIES[i],
                    "term": name,
                    "lift_rel": err,
                    "action_us": value,
                    "max_rate_gap": abs(h - truth).max(),
                }
            )
