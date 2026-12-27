"""E10-C8-V: substitute projected physical estimates or isolate a change on the value path."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from forecast import exports

from . import c8_heads as hd
from . import c8_kinetic as kn
from . import c8_study as study
from . import c8_value_fit as fit
from . import c8_values as v
from .c8 import require

CANDIDATES = ("removed", *(f"rank{n}" for n in v.RANKS), *v.VIEWS, "offset")


def weighted(w, x):
    return np.einsum("ip,ipd->pd", w, x)


def half_period(x):
    return np.roll(x.reshape(8, *hd.GRID, -1), hd.GRID[1] // 2, axis=2).reshape(x.shape)


def contrasts(x, level):
    if not level:
        return x - x[:1]
    return np.stack([kn.center(z) for z in x])


def predictions(w, fields, values, fitted, level):
    """Linear maps commute with the frozen attention-weighted sum over tokens."""
    y = weighted(w, contrasts(values, level))
    features = contrasts(fields, level)
    x = weighted(w, features)
    estimates = {"removed": np.zeros_like(y)}
    for rank in v.RANKS:
        u = fitted["q"][:, :rank]
        estimates[f"rank{rank}"] = y @ u @ u.T
    for name, ids in v.VIEWS.items():
        estimates[name] = x[:, v.columns(ids)] @ fitted["models"][name]
    estimates["offset"] = (
        weighted(w, half_period(features))[:, v.columns(v.PHYS)] @ fitted["models"]["all"]
    )
    require(tuple(estimates) == CANDIDATES, "Missing estimates")
    return y, estimates


def replacements(tape, fitted, fields, values, r, truth, args, check, direct):
    inv = np.linalg.inv(r.T)
    scores = []
    checks = []
    for i, reg in enumerate(fitted):
        y, predictions_by_name = predictions(tape.attention, fields, values @ r.T, reg, i == 0)
        if i == 1:
            require(
                np.linalg.norm(y - tape.message @ r.T) < 1e-4 * np.linalg.norm(y),
                "History alignment",
            )
        group = []
        for name, estimate in predictions_by_name.items():
            check()
            change = estimate - y
            # Use the intact attention result as the reference; replace just the designated part.
            substitute = tape.message + change @ inv
            forecast = tape.predict(substitute)
            if direct and name in ("removed", "all", "rank4"):
                checks.append(study.compare(tape.direct(args, substitute), forecast))
            group.append(
                np.r_[
                    np.square(change).sum(),
                    study.energy(forecast - tape.forecast),
                    study.energy(forecast - truth),
                ]
            )
        scores.append(np.stack(group))
    return np.stack(scores), max(checks, default=0.0)


def interventions(tape, history, values, r, args, scales, truth, check, direct):
    rows = []
    checks = []
    for name in v.INTERVENTIONS:
        check()
        moved = v.alternate(tape.model, args, history, name, scales)
        change = weighted(tape.attention, moved - values)
        substitute = tape.message + change
        pred = tape.predict(substitute)
        if direct and name in ("common", "charge_phi", "all"):
            checks.append(study.compare(tape.direct(args, substitute), pred))
        # Include the spatially uniform part of the change, not just its y fluctuations.
        rows.append(
            np.r_[
                np.square((moved[0] - values[0]) @ r.T).sum(),
                np.square(change @ r.T).sum(),
                study.energy(pred - tape.forecast),
                study.energy(pred - truth),
            ]
        )
    return np.stack(rows), max(checks, default=0.0)


@torch.inference_mode()
def run(root, weights, folder, device):
    out = folder / "validation"

    def check():
        v.guard(root, out)

    check()
    model, scales, markers, files = hd.prepare(root, weights, device)
    r = v.project(model)
    fitted, _ = fit.fits(folder / "pilot")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    manifest = {}
    for item, _, _ in hd.histories(root, "heads", scales, markers, files, check):
        grid = v.Grid.load(root, item)
        for p in v.POSITIONS:
            check()
            args = v.arguments(item, p, scales, device)
            tape, saved = v.capture(model, args)
            history = item.fields[p - 7 : p + 1]
            require(len(item.frame) == 200 and history.shape[0] == 8, "Tail shape")
            fields = v.physical(history, grid)[::-1]
            values = v.ordered(tape)
            error = fit.audit(values, tape)
            gram = fit.moments(fields[1::-1], values[1::-1], r)
            paths = v.path_terms(model, args, tape, saved, r)
            truth = scales.fields.apply(item.fields[p + 1], 0).astype(float)
            direct = p == v.POSITIONS[0] and item.case.power == 1
            replaced, err1 = replacements(
                tape, fitted, fields, values, r, truth, args, check, direct
            )
            edits, err2 = interventions(
                tape, history, values, r, args, scales, truth, check, direct
            )
            base = study.energy(tape.forecast - truth)
            name = f"{item.case.sid}-{p}.npz"
            manifest[name] = hd.persist(
                out,
                name,
                gram=gram,
                paths=paths,
                base=base,
                edits=edits,
                replaced=replaced,
                reconstruction=error,
                direct=max(err1, err2),
            )
            print(name, "seconds", round(time.monotonic() - start, 1), flush=True)
    check()
    hd.save(
        out,
        "heads",
        device,
        manifest,
        positions=v.POSITIONS,
        candidates=CANDIDATES,
        interventions=v.INTERVENTIONS,
        fit=exports.digest(folder / "pilot/done.json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    run(**vars(parser.parse_args()))
