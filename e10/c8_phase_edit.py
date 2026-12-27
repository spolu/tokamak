"""E10-C8-P: isolate the phase of the previous token in B2.H11's actual value path."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from . import c8_heads as hd
from . import c8_phase as ph
from . import c8_phase_law as law
from . import c8_stencil as st
from . import c8_study as study
from . import c8_values as v
from .c8 import require

NAMES = (
    "no_rotation",
    "no_amplitude",
    "no_pair",
    "physical",
    "pilot_speed",
    "reverse",
    "mean",
    "shifted",
    "previous",
)


def split(current, old):
    a, b = abs(current), abs(old)
    u, w = law.unit(current), law.unit(old)
    rotation = (a + b) * 0.5 * (w - u)
    amplitude = (b - a) * 0.5 * (w + u)
    return rotation, amplitude


def edits(z, velocity, speed):
    current, old, prior = z
    a, b = abs(current), abs(old)
    u, w = law.unit(current), law.unit(old)
    result = {"no_rotation": b * u, "no_amplitude": a * w, "no_pair": current}
    for key, delta in (
        ("physical", velocity),
        ("pilot_speed", speed * velocity),
        ("reverse", -velocity),
        ("mean", np.broadcast_to(velocity.mean(axis=2, keepdims=True), velocity.shape)),
        ("shifted", np.roll(velocity, hd.GRID[1] // 2, axis=2)),
    ):
        predicted = law.advect(old, delta)
        step = law.unit(predicted * old.conj())
        result[key] = b * u * step.conj()
    result["previous"] = b * u * law.unit(old * prior.conj()).conj()
    require(tuple(result) == NAMES, "Variant mismatch")
    return result


def measure(tape, axes, velocity, speed, truth, args, check, direct):
    z = axes.coordinates(v.ordered(tape)[:3])
    require(np.isfinite(z).all(), "Invalid phase")
    weight = tape.attention[1].reshape(hd.GRID)
    rotation, amplitude = split(z[0], z[1])
    np.testing.assert_allclose(rotation + amplitude, z[1] - z[0], rtol=1e-10, atol=1e-11)

    def ss(signal):
        return np.sum(abs(signal * weight) ** 2)

    power = np.array([ss(rotation), ss(amplitude), ss(z[1] - z[0])])
    np.testing.assert_allclose(power[:2].sum(), power[2], rtol=1e-10)
    scores = []
    errors = []
    for key, old in edits(z, velocity, speed).items():
        check()
        delta = (old - z[1]) * weight
        substitute = tape.message + axes.lift(delta)
        pred = tape.predict(substitute)
        if direct and key in ("no_rotation", "physical", "no_pair"):
            errors.append(study.compare(tape.direct(args, substitute), pred))
        scores.append(
            np.r_[
                np.sum(abs(delta) ** 2),
                study.energy(pred - tape.forecast),
                study.energy(pred - truth),
            ]
        )
    return {
        "scores": np.stack(scores),
        "base": study.energy(tape.forecast - truth),
        "power": power,
        "zeros": np.count_nonzero(z == 0),
        "direct": max(errors, default=0.0),
    }


@torch.inference_mode()
def run(root, weights, folder, device):
    out = folder / "edits"

    def check():
        ph.guard(root, out)

    check()
    speed = law.selection(law.read(folder, "pilot"))
    model, scales, markers, files = hd.prepare(root, weights, device)
    axes = ph.Axes.load(model, folder.parent / "values/pilot")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    manifest = {}
    for item, _, _ in hd.histories(root, "heads", scales, markers, files, check):
        check()
        require(len(item.frame) == 200, "Expected verified tail")
        static = ph.conditioning(item, scales, device)
        geo = ph.geometry(root, item)
        for p in ph.EDITS:
            check()
            args = ph.arguments(item.fields, p, scales, static)
            tape = st.capture(model, args)
            velocity = ph.drift(item.fields[p - 1, 8], *geo)[0]
            truth = scales.fields.apply(item.fields[p + 1], 0).astype(float)
            row = measure(tape, axes, velocity, speed, truth, args, check, p == ph.EDITS[0])
            name = f"{item.case.sid}-{p}.npz"
            manifest[name] = hd.persist(out, name, **row)
        print(item.case.sid, round(time.monotonic() - start, 1), flush=True)
    check()
    hd.save(
        out, "heads", device, manifest, edits=NAMES, axes=ph.PILOT, positions=ph.EDITS, speed=speed
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    run(**vars(parser.parse_args()))
