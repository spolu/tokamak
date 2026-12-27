"""CPU operator check before the E10-SEP-B kinetic launches. Requires pinned Gkeyll code."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from forecast import exports
from freerun import twins

from e9.score import write

from . import sep_phase, sep_trace
from .sep import LY


def apply(exe, edge, a, s):
    ndim = {4: 3, 5: 5}[a.ndim]
    if (
        edge not in (0, 1)
        or len(s) != 13
        or a.shape[1:] != ((12, 24, 8) if ndim == 3 else (12, 24, 2, 48))
    ):
        raise ValueError("Bad support")
    data = (-LY * s).astype("<f8").tobytes() + a.astype("<f8").tobytes()
    r = subprocess.run(
        [exe, str(ndim), str(edge), str(len(a))],
        input=data,
        capture_output=True,
        check=True,
        timeout=30,
    )
    arr = np.frombuffer(r.stdout, dtype="<f8").reshape(a.shape)
    if not np.isfinite(arr).all():
        raise ValueError("Invalid output")
    return arr


def norms(a):
    return np.linalg.norm(a.reshape(len(a), -1), axis=-1)


def harmonics(exe, delta):
    x, z = np.arange(13) / 300, np.linspace(-np.pi + 5e-11, np.pi - 5e-11, 17)
    shift = sep_trace.deck_winding(1.8, delta, x, z) / (2 * np.pi / 3)
    np.testing.assert_allclose(shift[:, 0], -shift[:, -1], atol=1e-12)
    rng = np.random.default_rng(505)
    for support in ((8,), (2, 48)):
        k = np.arange(1, 13)
        wave = np.exp(2j * np.pi * k[:, None, None] * np.arange(24) / 24)
        u = rng.normal(size=(2, 12, 12, 1, *support))
        a = (wave.reshape(*wave.shape, *([1] * len(support))) * (u[0] + 1j * u[1])).real
        for edge, sign in ((0, 1), (1, -1)):
            y = sign * shift[:, -1]
            ref, changed = [apply(exe, edge, a, y + sign * offset) for offset in (0, 0.5)]
            round_a = apply(exe, 1 - edge, ref, -y)
            round_b = apply(exe, 1 - edge, changed, -y - sign * 0.5)
            err = norms(changed - np.roll(ref, 12, axis=2)) / norms(a)
            phase = norms(changed - ref * (-1.0) ** k.reshape(-1, *([1] * (a.ndim - 1)))) / norms(a)
            both = norms(round_a - round_b) / norms(a)
            proj = None
            if support == (8,):
                proj = np.zeros(len(a))
                for block in ((0, 1, 2, 4), (3, 5, 6, 7)):
                    for d, field in ((y, ref), (y + sign * 0.5, changed)):
                        test = sep_trace.project(a[..., block], d)
                        proj = np.maximum(proj, norms(test - field[..., block]) / norms(a))
                if proj.max() > 1e-9:
                    raise ValueError("DG projection mismatch")
            if max(err.max(), phase.max(), both.max()) > 1e-9:
                raise ValueError("Incorrect phase or round trip")
            for i, mode in enumerate(k):
                yield {
                    "delta": delta,
                    "space": "3x" if support == (8,) else "3x2v",
                    "edge": edge,
                    "k": mode,
                    "permutation": err[i],
                    "sign": phase[i],
                    "round_difference": both[i],
                    "round_A": norms(round_a - a)[i] / norms(a)[i],
                    "round_B": norms(round_b - a)[i] / norms(a)[i],
                    "projection": "" if proj is None else proj[i],
                }


def traces(exe, root, pin):
    if exports.digest(root / "verified.json") != pin:
        raise ValueError("Unknown face sources")
    idx = json.loads((root / "verified.json").read_bytes())
    planes = []
    for frame in sep_trace.FRAMES:
        f = root / "native" / f"gkeyll_tcv_miller_scan_{sep_trace.SID}-field_{frame}.gkyl"
        exports.verify_file(f, idx[f.name])
        h, a = twins.decode(f.read_bytes())
        if h.meta["frame"] != frame or h.components != 8 or h.cells != (36, 24, 16):
            raise ValueError("Incorrect archived potential")
        planes.append(a[:12, :, [0, -1]].copy())
    lo, hi = np.stack(planes).transpose(3, 0, 1, 2, 4)
    s = sep_trace.deck_winding(
        1.7, -0.6, np.arange(13) / 300, np.linspace(-np.pi + 5e-11, np.pi - 5e-11, 17)
    )[:, -1] / (2 * np.pi / 3)
    a, b = [apply(exe, 0, hi, s + offset) for offset in (0, 0.5)]
    target = sep_trace.fluctuation(sep_trace.face(lo, -1))
    pa, pb = [sep_trace.fluctuation(sep_trace.face(t, 1)) for t in (a, b)]
    for name, pred in [("published", pa), ("phase", pb)]:
        err = norms(target - pred) / norms(target)
        for epoch, sl in [
            ("initial", slice(1)),
            ("earlier", slice(1, 59)),
            ("final", slice(59, None)),
        ]:
            yield {
                "driver": name,
                "epoch": epoch,
                "frames": len(err[sl]),
                "max_relative": err[sl].max(),
                "relative": np.linalg.norm((target - pred)[sl]) / np.linalg.norm(target[sl]),
                "below_1e6_inverse": int((err[sl] < 1e-6).sum()),
            }
    np.testing.assert_allclose(pb, np.roll(pa, 12, axis=2), atol=1e-8, rtol=1e-9)
    if not (norms(target - pa) < 1e-6 * norms(target)).all():
        raise ValueError("Archived face mismatches published driver")


def main(exe, stage, pin, dest):
    if any(
        os.path.lexists(p / "HOLD")
        for p in (
            dest,
            stage,
            stage / "native",
            stage.parent,
            Path("."),
            Path(".e0"),
            Path("e1"),
            Path("e1/.private"),
            Path("e10"),
            Path("results/E10/sep"),
        )
    ):
        raise RuntimeError("Hold")
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = [row for sign in sep_phase.SHAPES.values() for row in harmonics(exe, sign)]
    check = list(traces(exe, stage, pin))
    write(dest / "operator.csv", rows)
    write(dest / "operator-faces.csv", check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for a in ("exe", "stage", "dest"):
        cli.add_argument(a, type=Path)
    cli.add_argument("--pin", required=True)
    main(**vars(cli.parse_args()))
