"""Post-hoc control for the rank-two voltage edit. Match its size at every patch."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from forecast import exports
from freerun import fidelity, inputs

from . import c8, probe

SEED = 815
DRAWS = 8


def controls(w, draws=DRAWS):
    q = probe.potential_basis("x", "y")
    u = w @ q
    yield w - u @ q.T
    fixed, r = np.linalg.qr(u)
    rng = np.random.default_rng(SEED)
    for _ in range(draws):
        a = rng.standard_normal(fixed.shape)
        a -= fixed @ (fixed.T @ a)
        rotated = np.linalg.qr(a)[0] @ r
        # Any input h: ||rotated Q^T h|| = ||U Q^T h||. Unlike deletion,
        # the original encoded feature survives in its own hidden directions.
        np.testing.assert_allclose(rotated.T @ rotated, u.T @ u, atol=1e-12)
        np.testing.assert_allclose(rotated.T @ u, 0, atol=1e-12)
        yield w - rotated @ q.T


@torch.inference_mode()
def run(root, weights, out, device):
    c8.guard(root, out)
    torch.set_num_threads(3)
    receipts = root / "h1/receipts"
    markers = inputs.prepare(receipts).validation
    model, scales = c8.restore(weights, c8.archive(root), markers)
    model.to(device)
    cases = exports.cohort("validation")
    proofs = fidelity.tails(root / "fig11", cases)
    w = model.encoder.weight
    saved = w.clone()
    edits = [
        torch.as_tensor(a, dtype=w.dtype, device=device) for a in controls(w.cpu().double().numpy())
    ]
    result = {}
    for case, marker in zip(cases, markers, strict=True):
        c8.guard(root, out)
        history = fidelity.window(receipts, root / "fig11", case, marker, proofs[case.sid])
        args = tuple(
            torch.from_numpy(a[None]).to(device)
            for a in (
                scales.fields.apply(history.fields[92:100], 1),
                scales.geometry.apply(history.geometry, 0),
                scales.controls.apply(history.controls, 0),
            )
        )
        truth = torch.from_numpy(scales.fields.apply(history.fields[100], 0)[None])
        scores = []
        try:
            for edit in (saved, *edits):
                c8.guard(root, out)
                w.copy_(edit)
                scores.append(float(c8.fields_mse(model(*args).cpu(), truth).mean()))
        finally:
            w.copy_(saved)
        result[case.sid] = scores
        print(case.sid, "complete", flush=True)
    with out.open("x") as f:
        json.dump({"checkpoint": c8.CHECKPOINT, "runs": result}, f, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    run(**vars(parser.parse_args()))
