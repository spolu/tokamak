"""E10-SEP-C: check the full-turn Gkeyll operator against independent P1 quadrature."""

import argparse
import os
from pathlib import Path

import numpy as np

from e9.score import write

from . import sep_trace as trace
from .sep_operator import apply, norms
from .sep_phase import SHAPES

# In the pinned eval_3x2v_gkhyb_p1 basis, group 1, x, y, xy for each fixed
# (z, v_parallel, mu) basis factor. Neither z nor velocity changes under the shift.
BLOCKS = {
    8: ((0, 1, 2, 4), (3, 5, 6, 7)),
    48: (
        (0, 1, 2, 6),
        (3, 7, 8, 16),
        (4, 9, 10, 17),
        (5, 12, 13, 20),
        (11, 18, 19, 26),
        (14, 21, 22, 27),
        (15, 23, 24, 28),
        (25, 29, 30, 31),
        (32, 33, 34, 37),
        (35, 38, 39, 43),
        (36, 40, 41, 44),
        (42, 45, 46, 47),
    ),
}


def shifts(delta):
    x = np.arange(13) / 300
    z = np.linspace(-np.pi + 5e-11, np.pi - 5e-11, 17)
    phi = trace.deck_winding(1.8, delta, x, z) / (2 * np.pi / 3)
    np.testing.assert_allclose(phi[:, 0], -phi[:, -1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(2 * phi[:, -1], 3 * trace.q(x), atol=5e-6, rtol=0)
    return phi[:, -1]


def matrices(delta):
    """Lower donor index relative to target j, modulo 24. A, B and C respectively."""
    s = shifts(delta)
    table = np.zeros((3, 12, 24, 4, 4))
    for k, edges in enumerate((s, s + 0.5, 2 * s)):
        for i in range(12):
            for d, m in trace.projection(*np.multiply(24, edges[i : i + 2]), order=6).items():
                table[k, i, d % 24] += m
    return table


def direct(a, periods):
    # Batch and velocity indices are independent. Compare every subcell slope,
    # including the blocks with quadratic parallel-velocity variation.
    count = a.shape[0]
    grouped = a.reshape(count, 12, 24, -1, a.shape[-1])
    out = np.empty_like(grouped)
    for indices in BLOCKS[a.shape[-1]]:
        v = np.take(grouped, indices, axis=-1).transpose(0, 3, 1, 2, 4).reshape(-1, 12, 24, 4)
        projected = trace.project(v, periods, order=6)
        out[..., indices] = projected.reshape(count, -1, 12, 24, 4).transpose(0, 2, 3, 1, 4)
    return out.reshape(a.shape)


def check(exe, delta):
    s = shifts(delta)
    rng = np.random.default_rng(505)
    for space, support in (("3x", (8,)), ("3x2v", (2, 48))):
        k = np.arange(1, 13)
        wave = np.exp(2j * np.pi * k[:, None, None] * np.arange(24) / 24)
        u = rng.normal(size=(2, 12, 12, 1, *support))
        modes = (wave.reshape(*wave.shape, *([1] * len(support))) * (u[0] + 1j * u[1])).real
        constant = np.zeros_like(modes[:1])
        constant[..., 0] = 1
        a = np.concatenate((constant, modes))
        for edge, sign in ((0, 1), (1, -1)):
            y = sign * s
            original, turn = apply(exe, edge, a, y), apply(exe, edge, a, 2 * y)
            round_a = apply(exe, 1 - edge, original, -y)
            round_c = apply(exe, 1 - edge, turn, -2 * y)
            scale = norms(a)
            error = norms(turn - direct(a, 2 * y)) / scale
            baseline = norms(original - direct(a, y)) / scale
            if max(error.max(), baseline.max(), norms(turn - a)[0] / scale[0]) >= 1e-9 or np.any(
                norms(turn) > scale * (1 + 1e-9)
            ):
                raise ValueError(f"Native translation mismatch: {space}, {edge}, {delta}")
            columns = {
                "projection_A": baseline,
                "projection_C": error,
                "norm_A": norms(original) / scale,
                "norm_C": norms(turn) / scale,
                "round_A": norms(round_a - a) / scale,
                "round_C": norms(round_c - a) / scale,
            }
            for i in range(len(a)):
                yield {
                    "delta": delta,
                    "space": space,
                    "edge": edge,
                    "k": i,
                    **{name: v[i] for name, v in columns.items()},
                }


def main(exe, dest):
    if any(
        os.path.lexists(p / flag)
        for p in (
            dest,
            *dest.resolve().parents,
            *exe.resolve().parents,
            Path("e10"),
            Path("results"),
            Path("results/E10"),
            Path("results/E10/sep"),
            Path("results/E10/sep/turn"),
        )
        for flag in ("HOLD", "STOP")
    ):
        raise RuntimeError("Hold")
    rows = [row for sign in SHAPES.values() for row in check(exe, sign)]
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    write(dest / "operator.csv", rows)
    for sid, delta in SHAPES.items():
        with (dest / (sid + ".npy")).open("xb") as f:
            np.save(f, matrices(delta))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("exe", type=Path)
    cli.add_argument("dest", type=Path)
    main(**vars(cli.parse_args()))
