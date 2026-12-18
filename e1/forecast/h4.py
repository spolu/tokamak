"""Paired H=4 fits: identical sampled origins and optimizer, only initial weights differ."""

import torch

from .exports import digest
from .fit import Schedule, train
from .h4_scan import BATCHES
from .model import AxialT
from .panels import SCALE_PIN, prepare
from .training import contract

PARENT_REVISION = "c4378ae4f0aa24855be440a15935a43da58358d1"


def schedule(batch, parent_sha256=None):
    if batch not in BATCHES:
        raise ValueError("Unscanned batch")
    return Schedule(
        horizon=4,
        batch=batch,
        updates=25_000 // batch,
        warmup=1000 // batch,
        log_every=200 // batch,
        recover_every=1000 // batch,
        select_at=tuple(n // batch for n in (5000, 15000, 25000)),
        sample_seed=117,
        initialization="h1-01/25000" if parent_sha256 else "scratch",
        parent_sha256=parent_sha256,
    )


def initialize(model, scales, valid, parent, sha256):
    """Use a pinned H=1 model, never its optimizer, scheduler or RNG."""
    if parent is None and sha256 is None:
        return
    if parent is None or not sha256 or digest(parent) != sha256:
        raise ValueError("Unverified parent checkpoint")
    state = torch.load(parent, map_location="cpu", weights_only=True)
    identity = state["identity"]
    settings = identity["settings"]
    expected = contract(model, scales, revision=PARENT_REVISION, settings=settings)
    if (
        identity != expected
        or settings["horizon"] != 1
        or state["step"] != 25000
        or settings["scales"] != SCALE_PIN
        or settings["validation_markers"] != [r.marker_sha256 for r in valid]
    ):
        raise ValueError("Wrong H=1 model, data or transforms")
    model.load_state_dict(state["model"], strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite parent weights")


def launch(root, dest, revision, publish, guard, *, batch, parent=None, sha256=None):
    if (
        torch.cuda.device_count() != 1
        or "H100" not in torch.cuda.get_device_name()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Need one H100")
    plan = schedule(batch, sha256)
    guard()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    print(
        "H=4",
        plan.initialization,
        "batch",
        plan.batch,
        "recompute",
        False,
        torch.cuda.get_device_name(),
        torch.__version__,
        flush=True,
    )
    training, valid, baseline = prepare(root, "cuda")
    guard()
    counts = tuple(sum(map(len, p.four)) for p in (training, valid))
    if counts != (26774, 12480):
        raise ValueError("Unexpected four-step support")
    torch.manual_seed(plan.seed)
    model = AxialT()
    initialize(model, training.scales, valid.runs, parent, sha256)
    print("verified H=1 controls, H=4 support and initialization", counts, flush=True)
    return train(model.cuda(), training, valid, baseline, dest, revision, publish, guard, plan=plan)
