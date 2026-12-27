"""E10-C8-D: pilot-only spatial offsets and held-profile controls."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from forecast import exports
from scipy.optimize import minimize_scalar

from . import c8_drift as d
from . import c8_drift_fit as fit
from . import c8_drift_score as score
from . import c8_heads as hd
from . import c8_phase as ph
from . import c8_phase_law as law
from . import c8_stencil as st
from . import c8_study as study
from . import c8_values as values
from .c8 import require

RULES = (
    "stationary",
    "measured",
    "legacy",
    "half",
    "older",
    "frozen",
    "training",
    "constant",
    "radial",
    "spatial",
)


def optimum(spectrum):
    """Maximize Re Σ C_k exp(i k θ) over one period; refine every grid-local maximum."""
    grid = np.linspace(-6.0, 6.0, 720, endpoint=False)
    terms = np.exp(1j * grid[:, None] * fit.WAVE)
    flat = spectrum.reshape(-1, len(fit.WAVE))
    scores = (terms @ flat.T).real.T
    answer = []
    for coeff, row in zip(flat, scores, strict=True):
        require(np.ptp(row) > 0, "Unidentified offset")
        peaks = grid[(row >= np.roll(row, 1)) & (row >= np.roll(row, -1))]

        def objective(x, c=coeff):
            return -np.real(c @ np.exp(1j * x * fit.WAVE))

        candidates = [
            minimize_scalar(
                objective,
                bounds=(q - 1 / 60, q + 1 / 60),
                method="bounded",
                options={"xatol": 1e-10},
            )
            for q in peaks
        ]
        require(all(r.success for r in candidates), "Offset fit failed")
        best = min(candidates, key=lambda r: r.fun)
        require(-best.fun >= row.max() - 1e-11, "Grid beats refinement")
        answer.append((best.x + 6) % 12 - 6)
    return np.array(answer).reshape(spectrum.shape[:-1])


def calibration(folder):
    x, c, _, average = fit.pilots(folder)
    adv = x[..., 0] + x[..., 1]
    corrected = (c * np.exp(1j * adv[..., None] * fit.WAVE)).reshape(-1, 18, 8, 5).sum(0)
    return {
        "constant": optimum(corrected.sum((0, 1))),
        "radial": optimum(corrected.sum(1))[:, None],
        "spatial": optimum(corrected),
        "training": average[1] * 0.5,
    }


def shifts(now, stale, frozen, offset):
    e = now[0]
    return np.stack(
        (
            0 * e,
            e,
            1.25 * e,
            e + 0.5 * now[1],
            e + 0.5 * stale[1],
            e + 0.5 * frozen,
            *(e + offset[k] for k in RULES[6:]),
        )
    )


def validity(frame):
    p = frame[6:8].astype(float)
    n = frame[:2].astype(float)
    return np.stack(
        [
            np.stack(
                [
                    (f[:, sl] <= 0).sum((1, 2, 3))
                    for f in (p, p.mean(2, keepdims=True), n, n.mean(2, keepdims=True))
                ]
            )
            for sl in (slice(12), slice(12, None))
        ]
    )


def phase_scores(folder, out, offset, check):
    initial = {}
    manifest = {}
    for case, pos, r in fit.records(folder, "heads"):
        check()
        if pos == ph.POSITIONS[0]:
            initial[case] = r["d"][1]
            continue
        delta = shifts(r["d"], r["stale"], initial[case], offset)
        loss = np.stack(
            [
                score.phase_losses(r["now"][:1], r[key][:1], i * delta)[:, :, 0, 0]
                for i, key in enumerate(("label", "later"), 1)
            ]
        )
        name = f"{case.sid}-{pos}.npz"
        manifest[name] = hd.persist(out, name, loss=loss)
    hd.save(out, "heads", "cpu", manifest, rules=RULES, positions=ph.POSITIONS[1:])
    return initial


@torch.inference_mode()
def run(root, weights, folder, device):
    out = folder / "offset"

    def check():
        d.guard(root, out)

    check()
    offset = calibration(folder)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    hd.persist(out, "fit.npz", **offset)
    frozen = phase_scores(folder, out, offset, check)
    print("offsets and phase complete", flush=True)
    out = folder / "offset-edits"
    check()
    model, scales, markers, files = hd.prepare(root, weights, device)
    axes = ph.Axes.load(model, folder.parent / "values/pilot")
    original = iter(hd.records(folder / "edits", "heads", ph.EDITS))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    manifest = {}
    for item, _, _ in hd.histories(root, "heads", scales, markers, files, check):
        grid, _ = ph.geometry(root, item)
        static = ph.conditioning(item, scales, device)
        bad = sum(validity(item.fields[p]) for p in ph.POSITIONS)
        for p in ph.EDITS:
            check()
            case, pos, r = next(original)
            require(case == item.case and p == pos and p - 1 > ph.POSITIONS[0], "Wrong edit origin")
            now, stale = (d.profiles(item.fields[j], grid)[0] for j in (p - 1, p - 5))
            delta = shifts(now, stale, frozen[case], offset)
            tape = st.capture(model, ph.arguments(item.fields, p, scales, static))
            current, old = axes.coordinates(values.ordered(tape)[:2])
            held = law.unit(current) * abs(old)
            weight = tape.attention[1].reshape(hd.GRID)
            truth = scales.fields.apply(item.fields[p + 1], 0).astype(float)
            errors = []
            for pred in d.shift(old, delta):
                check()
                changed = held * law.unit(pred * old.conj()).conj()
                message = tape.message + axes.lift((changed - old) * weight)
                forecast = tape.predict(message)
                errors.append(study.energy(forecast - truth))
            np.testing.assert_allclose(
                errors[:4], r["scores"][[score.RULES.index(k) for k in RULES[:4]], 10:], rtol=2e-4
            )
            name = f"{case.sid}-{p}.npz"
            manifest[name] = hd.persist(out, name, errors=np.stack(errors), bad=bad)
        print(item.case.sid, round(time.monotonic() - start, 1), flush=True)
    check()
    hd.save(
        out,
        "heads",
        device,
        manifest,
        rules=RULES,
        positions=ph.EDITS,
        fit=exports.digest(folder / "offset/fit.npz"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    run(**vars(parser.parse_args()))
