"""E10-C8-D: score fixed signed-drift recipes without future-state inputs."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from forecast import exports

from . import c8_drift as d
from . import c8_drift_fit as fit
from . import c8_heads as hd
from . import c8_phase as ph
from . import c8_phase_law as law
from . import c8_stencil as st
from . import c8_study as study
from . import c8_values as values
from .c8 import require

RULES = ("stationary", *fit.NAMES, "half", "training", "stale")
CHECKPOINT = "d49b04a5d39081831e564b35fa3b5937f0bfe1dff5c4dbb2bd24e3962ef49233"
GRIDS = ("native", "fourth", "coarse")
CONTROL = ("real12", "real24", "pure12", "pure24")


def candidates(data, stale, coeff, training):
    x = fit.design(data)
    terms = [np.zeros_like(data[0]), *(x @ coeff[key] for key in fit.NAMES)]
    terms.append(data[0] + 0.5 * data[1])
    for other in (training, stale):
        terms.append(data[0] + np.einsum("s,sxz->xz", coeff["pressure"][2:], other[1:]))
    return np.stack(terms)


def phase_losses(z, target, steps):
    # z and target have an explicit field dimension. All estimates use only z and the origin drift.
    shifted = d.shift(z[None], steps[:, None])
    score = law.losses(z, target, shifted)
    require(np.isfinite(score).all(), "Invalid phase")
    return law.regions(score)


def modal(z, target, steps):
    c, w = fit.cross(z, target)
    factors = np.exp(1j * steps[..., None] * fit.WAVE)
    loss = w - (c * factors[:, None]).real
    return np.stack([loss[:, :, area].sum((2, 3)) for area in ph.REGIONS.values()])


def measure(row, coeff, training):
    steps = candidates(row["d"], row["stale"], coeff, training)
    z = row["now"]
    primary = []
    bands = []
    numerical = []
    for j, key in enumerate(("label", "later"), 1):
        end = row[key]
        primary.append(phase_losses(z, end, j * steps))
        bands.append(modal(z, end, j * steps))
        checks = []
        for name in CONTROL:
            count = int(name[-2:])
            factor = count // 12
            x = z[1] if factor == 1 else row["n24"]
            target = (
                (end[1] if factor == 1 else row["density24_" + str(j)])
                if name.startswith("real")
                else row["null" + str(count) + "_" + str(j)]
            )
            checks.append(phase_losses(x[None], target[None], j * factor * steps)[:, :, 0, 0])
        numerical.append(checks)
    sensitivity = [primary[0][:, :, 0, 0]]
    for name in GRIDS[1:]:
        alternative = candidates(row[name], row["stale"], coeff, training)
        sensitivity.append(phase_losses(z[:1], row["label"][:1], alternative)[:, :, 0, 0])
    # The finite patch rotation of a single resolved mode is exact at the E-only velocity.
    wave = np.exp(2j * np.pi * 3 * law.IY / 12)
    err = 0.0
    for k in (1, 2):
        exact = np.exp(2j * np.pi * 3 * (law.IY - k * row["d"][0, :, None, :]) / 12)
        err = max(err, float(np.max(abs(d.shift(wave, k * row["d"][0]) - exact))))
    require(err < 1e-10, "Resolved phase mismatch")
    gram = np.stack(
        [
            a.reshape(3, -1) @ a.reshape(3, -1).T
            for sl in ph.REGIONS.values()
            for a in [row["d"][:, sl]]
        ]
    )
    return {
        "loss": np.stack(primary),
        "modes": np.stack(bands),
        "null": np.array(numerical),
        "sensitivity": np.stack(sensitivity),
        "gram": gram,
        "resolved_error": err,
        **{k: row[k] for k in ("n_min", "bad_n", "bad_pressure", "bad_pressure_mean")},
    }


def score(root, folder):
    out = folder / "scores"
    d.guard(root, out)
    coeff, training, _ = fit.fitted(folder)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = {}
    for case, p, row in fit.records(folder, "heads"):
        d.guard(root, out)
        name = f"{case.sid}-{p}.npz"
        manifest[name] = hd.persist(out, name, **measure(row, coeff, training))
        if p == ph.POSITIONS[-1]:
            print(case.sid, "scored", flush=True)
    hd.save(
        out,
        "heads",
        "cpu",
        manifest,
        rules=RULES,
        fit=exports.digest(folder / "fit/done.json"),
        source=exports.digest(folder / "heads/done.json"),
        positions=ph.POSITIONS,
    )


def intervene(tape, axes, steps, truth, args, check, direct):
    current, old = axes.coordinates(values.ordered(tape)[:2])
    held = law.unit(current) * abs(old)
    scores = []
    errors = []
    predicted = d.shift(old, steps)
    for key, trial in zip(RULES, predicted, strict=True):
        check()
        u = law.unit(trial * old.conj())
        delta = tape.attention[1].reshape(hd.GRID) * (held * u.conj() - old)
        estimate = tape.message + axes.lift(delta)
        pred = tape.predict(estimate)
        if direct and key in ("pressure", "half", "gain"):
            errors.append(study.compare(tape.direct(args, estimate), pred))
        scores.append(
            np.r_[
                np.sum(abs(delta) ** 2),
                study.energy(pred - tape.forecast),
                study.energy(pred - truth),
            ]
        )
    return np.stack(scores), max(errors, default=0.0)


@torch.inference_mode()
def edits(root, weights, folder, device):
    out = folder / "edits"

    def check():
        d.guard(root, out)

    check()
    coeff, training, _ = fit.fitted(folder)
    model, scales, markers, files = hd.prepare(root, weights, device)
    axes = ph.Axes.load(model, folder.parent / "values/pilot")
    p = folder.parent / "phase/profile-edits"
    require(exports.digest(p / "done.json") == CHECKPOINT, "Different E10-C8-P comparison")
    control = iter(hd.records(p, "heads", ph.EDITS))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = {}
    start = time.monotonic()
    for item, _, _ in hd.histories(root, "heads", scales, markers, files, check):
        grid, _ = ph.geometry(root, item)
        static = ph.conditioning(item, scales, device)
        require(len(item.frame) == 200, "Expected verified tail")
        for pos in ph.EDITS:
            check()
            case, expected, r = next(control)
            require(case == item.case and pos == expected, "Mismatched control")
            args = ph.arguments(item.fields, pos, scales, static)
            tape = st.capture(model, args)
            now = d.profiles(item.fields[pos - 1], grid)[0]
            stale = d.profiles(item.fields[pos - 5], grid)[0]
            steps = candidates(now, stale, coeff, training)
            truth = scales.fields.apply(item.fields[pos + 1], 0).astype(float)
            scores, delta = intervene(tape, axes, steps, truth, args, check, pos == ph.EDITS[0])
            np.testing.assert_allclose(scores[:3], r["scores"][:3], rtol=2e-4)
            base = study.energy(tape.forecast - truth)
            np.testing.assert_allclose(base, r["base"], rtol=2e-4)
            name = f"{case.sid}-{pos}.npz"
            manifest[name] = hd.persist(
                out,
                name,
                scores=scores,
                base=base,
                direct=delta,
                control_error=np.max(abs(scores[:3] / r["scores"][:3] - 1)),
            )
        print(item.case.sid, round(time.monotonic() - start, 1), flush=True)
    check()
    hd.save(
        out,
        "heads",
        device,
        manifest,
        rules=RULES,
        fit=exports.digest(folder / "fit/done.json"),
        source=CHECKPOINT,
        positions=ph.EDITS,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--edit", action="store_true")
    a = parser.parse_args()
    if a.edit:
        edits(a.root, a.weights, a.folder, a.device)
    else:
        score(a.root, a.folder)
