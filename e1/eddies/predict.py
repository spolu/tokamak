"""Build small private trajectories from a verified checkpoint and validation exports."""

import argparse
import json
import os
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from forecast.big import build
from forecast.data import CONTROLS, FIELDS, GRID, STATIC, load, origins
from forecast.exports import PIN, cohort, digest
from forecast.panels import SCALE_FILE, SCALE_PIN
from forecast.stats import Transform

from .profiles import PRIVATE, PROFILES, ROOT, XL, XL_1M, M

CASES = tuple(c for c in cohort("validation") if c.power == 1.0)
START, STEPS, HISTORY = 350, 100, 4
VARIANT = "faft-zero"


def guard():
    for p in (
        ROOT.parent,
        ROOT,
        PRIVATE.parent,
        PRIVATE,
        PRIVATE / "inputs",
        PRIVATE.parent / "e2",
        PRIVATE.parent / "double",
        PRIVATE.parent / "bigxl",
        XL.folder,
        XL_1M.folder,
        ROOT.parent / ".e0",
    ):
        if os.path.lexists(p / "HOLD"):
            raise RuntimeError("HOLD")


def require_endpoint(state, profile):
    ident = state["identity"]
    settings = ident["settings"]
    if (
        state["step"] != settings["updates"]
        or state["step"] * settings["batch"] != profile.targets
        or ident["revision"] != profile.revision
        or ident["model"]
        != {
            "depth": 6,
            "width": profile.width,
            "heads": profile.width // 32,
            "grid": GRID,
            "variant": VARIANT,
        }
        or settings["warmup"] != settings["updates"] // 50
        or settings["seed"] != 17
    ):
        raise ValueError(f"Wrong architecture or training schedule for {profile.label}")


def checkpoint(path, expected, profile=M):
    guard()
    if digest(path) != expected or digest(SCALE_FILE) != SCALE_PIN:
        raise ValueError("Unverified checkpoint or scales")
    state = torch.load(path, weights_only=True, map_location="cpu")
    require_endpoint(state, profile)
    ident = state["identity"]
    settings = ident["settings"]
    if (
        ident["panel"] != "train32"
        or ident["split"] != PIN
        or ident["history"] != HISTORY
        or tuple(ident["field_order"]) != FIELDS
        or tuple(ident["controls"]) != CONTROLS
        or tuple(ident["static"]) != tuple(STATIC.items())
        or settings["support_history"] != 32
        or settings["horizon"] != 1
        or settings["batch"] != 4
        or settings["scales"] != SCALE_PIN
    ):
        raise ValueError("Not a matched FAFT zero-shift model")
    model = build(profile.size)
    if sum(p.numel() for p in model.parameters()) != profile.parameters:
        raise ValueError("Unexpected parameter count")
    model.load_state_dict(state["model"], strict=True)
    # Both XL runs have identical architectures. Bind the weights to the verified endpoint.
    model.replay_endpoint = (profile, expected)
    transforms = {
        k: Transform(**{key: np.asarray(value) for key, value in t.items()})
        for k, t in ident["transforms"].items()
    }
    frozen = json.loads(SCALE_FILE.read_bytes())["moment9"]
    for key in ("mean", "std"):
        np.testing.assert_allclose(getattr(transforms["fields"], key), frozen[key], rtol=1e-10)
    pins = dict(zip(cohort("validation"), settings["validation_markers"], strict=True))
    return model.eval(), transforms, pins


@torch.inference_mode()
def predict(model, frames, geometry, controls):
    """The first four snapshots are real. Do not mix the two feedback policies."""
    if len(frames) <= HISTORY:
        raise ValueError("No targets")

    def step(hist):
        y = model(hist[None], geometry[None], controls[None])[0].float()
        if y.shape != frames.shape[1:] or not torch.isfinite(y).all():
            raise ValueError("Invalid prediction")
        return y

    hist = frames[:HISTORY].clone()
    rollout = []
    for _ in range(len(frames) - HISTORY):
        guard()
        y = step(hist)
        rollout.append(y)
        hist = torch.cat((hist[1:], y[None]))
    # Separate pass: only observed frames before each target. Never feed y to this pass.
    resets = []
    for i in range(len(rollout)):
        guard()
        resets.append(step(frames[i : i + HISTORY]))
    torch.testing.assert_close(rollout[0], resets[0])
    return torch.stack(rollout), torch.stack(resets)


def window(frame):
    (origin,) = np.flatnonzero(frame == START)
    if origin not in origins(frame, STEPS, history=32):
        raise ValueError("No contiguous history/targets at the requested origin")
    return slice(origin - HISTORY + 1, origin + STEPS + 1)


def infer(case, model, transforms, pins, expected, profile=M):
    if case not in CASES:
        raise ValueError("Not a 1 MW validation example")
    guard()
    if model.replay_endpoint != (profile, expected):
        raise ValueError("Wrong replay destination or checkpoint for this model")
    folder = profile.folder / "trajectories"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = folder / f"{case.sid}.npz"
    if dest.exists():
        raise FileExistsError(dest)
    run = load(PRIVATE / "inputs", case)
    if run.marker_sha256 != pins[case]:
        raise ValueError("Validation export differs from the training record")
    sl = window(run.frame)
    with np.load(PRIVATE / "inputs" / case.prefix / "core/geometry.npz", allow_pickle=False) as g:
        for k, n, bounds in zip(
            "xyz",
            GRID,
            [(0, 0.12), (-0.09213463587281424, 0.09213463587281424), (-np.pi, np.pi)],
            strict=True,
        ):
            np.testing.assert_allclose(g[k], np.linspace(*bounds, n + 1), atol=1e-9)
    obs = run.fields[sl].copy()
    x = torch.from_numpy(transforms["fields"].apply(obs, 1))
    g = torch.from_numpy(transforms["geometry"].apply(run.geometry, 0))
    c = torch.from_numpy(transforms["controls"].apply(run.controls, 0))
    free, reset = predict(model, x, g, c)
    # Store model outputs in standardized space. The viewer converts them back to physical units.
    with NamedTemporaryFile(dir=folder) as tmp:
        np.savez(
            tmp,
            obs=obs,
            free=free.numpy(),
            reset=reset.numpy(),
            frame=run.frame[sl],
            time_s=run.time_s[sl],
            mean=transforms["fields"].mean,
            std=transforms["fields"].std,
            case=case.sid,
            fields=FIELDS,
            variant=VARIANT,
            targets=profile.targets,
            width=profile.width,
            checkpoint=expected,
            marker=pins[case],
        )
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, dest)
    print(case.sid, "saved", len(free), "free and", len(reset), "reset predictions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha256", required=True, help="Trusted selected checkpoint SHA-256")
    parser.add_argument("--case", choices=[c.sid for c in CASES])
    parser.add_argument("--model", choices=PROFILES, default="m-200k")
    args = parser.parse_args()
    profile = PROFILES[args.model]
    os.umask(0o077)
    torch.set_num_threads(4 if profile == M else 8)
    m, scales, pins = checkpoint(profile.folder / "faft-zero.pt", args.sha256, profile)
    for case in CASES:
        if args.case is None or case.sid == args.case:
            infer(case, m, scales, pins, args.sha256, profile)


if __name__ == "__main__":
    main()
