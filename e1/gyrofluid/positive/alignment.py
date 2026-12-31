"""Post hoc phase diagnostic. Neither align trajectories nor change acceptance tests."""

import csv
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.limiter import compare, run
from gyrofluid.spatial import cases, score


def phase(a, b, *, collect=None):
    # Positive roll shifts model a toward larger y index. Overlap is
    # a sum over x,z with one complex value per nonzero binormal k.
    ny = a.shape[1]
    score.require(a.shape == b.shape and ny in (24, 48), "phase layout")
    a, b = [v - v[:, :1] for v in (a, b)]
    a, b = [v - v.mean(axis=1, keepdims=True) for v in (a, b)]
    x, y = [np.fft.rfft(v, axis=1, norm="forward")[:, 1:] for v in (a, b)]

    def inner(p, q):
        return (p.conj() * q).sum(axis=(0, 2))

    cross = inner(x, y)
    left, right = inner(x, x).real, inner(y, y).real
    w = np.full(cross.size, 2.0)
    w[-1] = 1.0
    scale = np.sqrt((w @ left) * (w @ right))
    modes = []
    for k, (c, norm) in enumerate(zip(cross, np.sqrt(left * right), strict=True), start=1):
        modes.append(
            {
                "k": k,
                "signed": score.ratio(c.real, norm),
                "coherence": score.ratio(abs(c), norm),
                "phase_deg": float(np.angle(c, deg=True)) if abs(c) else None,
            }
        )
    fields = {
        "signed": None,
        "best_integer": None,
        "roll": None,
        "independent_phases": None,
        "power_bound": None,
    }
    if scale:
        corr = np.fft.irfft(np.r_[0.0, cross], n=ny, norm="forward") / scale
        best = int(np.argmax(corr))
        direct = np.array([np.sum(np.roll(a, s, axis=1) * b) for s in range(ny)])
        direct /= np.sqrt(np.sum(a * a) * np.sum(b * b))
        np.testing.assert_allclose(corr, direct, atol=2.0e-12, rtol=0.0)
        if collect is not None:
            collect.extend(
                {"roll": s, "cosine": float(corr[s])} for s in range(1 - ny // 2, ny // 2 + 1)
            )
        top = w @ np.abs(cross) / scale
        bound = w @ np.sqrt(left * right) / scale
        score.require(
            corr.max() <= top + 1.0e-12 and top <= bound + 1.0e-12 and bound <= 1.0 + 1.0e-12,
            "phase bounds",
        )
        fields.update(
            signed=corr[0],
            best_integer=corr[best],
            roll=best if best <= ny // 2 else best - ny,
            independent_phases=top,
            power_bound=bound,
        )
    return fields, modes


def measure(root, folder, source, location, out):
    inputs.guard(root, folder, source, location, out)
    with (location / "sectors.csv").open() as f:
        sectors = list(csv.DictReader(f))
    gains = compare.keyed(source / "gains.csv", ("k",))
    summary = []
    modes = []
    shifts = []
    for sid, ny in run.GRIDS:
        _, snaps = cases.load(root, sid, ny)
        control = {}
        for tag in run.frames(sid, ny)[1:]:
            points = []
            start, truth = (snaps[f][1][0, ..., 0] for f in (tag, tag + 1))
            prior, _ = phase(start, truth, collect=points)
            control[tag] = (prior, {p["roll"]: p["cosine"] for p in points})
        for r in sectors:
            if r["run"] != sid or int(r["ny"]) != ny:
                continue
            key = tuple(r[k] for k in compare.LABELS)
            path = folder / run.name(key) / "final.f64"
            inputs.guard(path)
            a = np.fromfile(path, "<f8").reshape(2, 36, 16, ny, 8, int(r["moments"]))
            tag = int(r["frame"])
            ref = snaps[tag + 1][1][0, ..., 0]
            curve = []
            stats, targets = phase(a[0, ..., 0].mean(-1).swapaxes(1, 2), ref, collect=curve)
            label = {k: r[k] for k in (*compare.LABELS, "screen_pass", "active_pass")}
            baseline, controls = control[tag]
            shifts.extend(
                label | point | {"persistence": controls[point["roll"]]} for point in curve
            )
            np.testing.assert_allclose(stats["signed"], float(r["model_cosine"]), atol=1.0e-10)
            np.testing.assert_allclose(baseline["signed"], float(r["start_cosine"]), atol=1.0e-10)
            summary.append(label | stats | {"start_" + k: v for k, v in baseline.items()})
            for k in score.targets(sid, ny, tag):
                v = targets[k - 1]
                np.testing.assert_allclose(
                    v["signed"], float(gains[(*key, str(k))]["cosine"]), atol=1.0e-9
                )
                modes.append(label | v)
    score.require(len(modes) == sum(bool(r["gain"]) for r in gains.values()), "fixed targets")
    response.output(out, {"alignment": summary, "target_phase": modes, "shifts": shifts})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
