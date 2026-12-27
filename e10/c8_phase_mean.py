"""E10-C8-P: distinguish current, frozen and cross-run mean drift using the same held axes."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from . import c8_heads as hd
from . import c8_phase as ph
from . import c8_phase_edit as edit
from . import c8_phase_law as law
from . import c8_stencil as st
from . import c8_study as study
from . import c8_values as v
from .c8 import require

SOURCES = ("current", "frozen", "training")
EXTRA = ("full_xy", "unaveraged_y")
SCALES = (1.0, 1.25)
VARIANTS = tuple(f"{name}_{s:g}" for name in (*SOURCES, *EXTRA) for s in SCALES)
PROFILE = VARIANTS[: len(SOURCES) * len(SCALES)]


def profile(velocity):
    return velocity[1].mean(axis=1, keepdims=True)


def average(velocity, first, pilot):
    for p in (profile(velocity), first, pilot):
        y = np.broadcast_to(p, hd.GRID)
        yield np.stack([np.zeros_like(y), y])


def modal(now, label, displacement):
    """Orthogonal FFT along y. Both signs in each nonzero, non-Nyquist band."""
    n = hd.GRID[1]
    k = np.arange(1, n // 2)
    angles = -2j * np.pi * displacement * np.fft.fftfreq(n)[:, None]
    base, truth = (np.fft.fft(a, axis=-2, norm="ortho") for a in (now, label))
    variants = np.stack((base, *(base * np.exp(s * angles) for s in SCALES)))
    errors = law.losses(base, truth, variants)[:, :, 0]
    folded = errors[:, :, :, k, :] + errors[:, :, :, -k, :]
    return np.stack([folded[:, :, sl].sum((2, 4)) for sl in ph.REGIONS.values()])


def baseline(folder, check):
    total = []
    for _, _, row in hd.records(folder / "pilot", "pilot", hd.POSITIONS):
        check()
        total.append(profile(row["velocity"]))
    return np.mean(total, axis=0)


def field_test(folder, training, out, check):
    first = {}
    manifest = {}
    for case, p, row in hd.records(folder / "heads", "heads", ph.POSITIONS):
        check()
        velocity = row["velocity"]
        if p == ph.POSITIONS[0]:
            first[case] = profile(velocity)
            continue
        only_y = velocity.copy()
        only_y[0] = 0
        z = row["now"]
        next_z = row["label"]
        velocities = (*average(velocity, first[case], training), velocity, only_y)
        candidates = np.stack([z, *(law.advect(z, s * d) for d in velocities for s in SCALES)])
        losses = law.regions(law.losses(z, next_z, candidates))
        modes = modal(z, next_z, profile(velocity))
        name = f"{case.sid}-{p}.npz"
        manifest[name] = hd.persist(out, name, loss=losses, modal=modes)
    check()
    hd.save(out, "heads", "cpu", manifest, axes=ph.PILOT, variants=VARIANTS)
    return first


def intervene(tape, axes, velocity, first, training, truth, check):
    current, old = axes.coordinates(v.ordered(tape)[:2])
    held = law.unit(current) * abs(old)
    scores = []

    def evaluate(replacement):
        check()
        move = (replacement - old) * tape.attention[1].reshape(hd.GRID)
        pred = tape.predict(tape.message + axes.lift(move))
        scores.append(
            np.r_[
                np.sum(abs(move) ** 2),
                study.energy(pred - tape.forecast),
                study.energy(pred - truth),
            ]
        )

    evaluate(held)
    for delta in average(velocity, first, training):
        for s in SCALES:
            predicted = law.advect(old, s * delta)
            evaluate(held * law.unit(predicted * old.conj()).conj())
    return np.stack(scores)


@torch.inference_mode()
def run(root, weights, folder, device):
    out = folder / "profiles"

    def check():
        ph.guard(root, out)

    check()
    require(law.selection(law.read(folder, "pilot")) == SCALES[1], "Different speed check")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    training = baseline(folder, check)
    first = field_test(folder, training, out, check)
    print("field controls complete", flush=True)
    out = folder / "profile-edits"
    check()
    model, scales, markers, files = hd.prepare(root, weights, device)
    axes = ph.Axes.load(model, folder.parent / "values/pilot")
    original = {(c.sid, p): r for c, p, r in hd.records(folder / "edits", "heads", ph.EDITS)}
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = {}
    start = time.monotonic()
    for item, _, _ in hd.histories(root, "heads", scales, markers, files, check):
        geo = ph.geometry(root, item)
        static = ph.conditioning(item, scales, device)
        for p in ph.EDITS:
            check()
            require(ph.POSITIONS[0] < p - 1, "Frozen velocity not yet observed")
            tape = st.capture(model, ph.arguments(item.fields, p, scales, static))
            velocity = ph.drift(item.fields[p - 1, 8], *geo)[0]
            truth = scales.fields.apply(item.fields[p + 1], 0).astype(float)
            scores = intervene(tape, axes, velocity, first[item.case], training, truth, check)
            prev = original[item.case.sid, p]
            np.testing.assert_allclose(
                scores[0], prev["scores"][edit.NAMES.index("no_rotation")], rtol=2e-4
            )
            name = f"{item.case.sid}-{p}.npz"
            manifest[name] = hd.persist(out, name, base=prev["base"], scores=scores)
        print(item.case.sid, round(time.monotonic() - start, 1), flush=True)
    check()
    hd.save(
        out,
        "heads",
        device,
        manifest,
        edits=("no_rotation", *PROFILE),
        axes=ph.PILOT,
        positions=ph.EDITS,
        speed=SCALES[1],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    run(**vars(parser.parse_args()))
