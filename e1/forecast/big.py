"""E2d: independent FAFT zero-shift fits on the 2× and 5× schedules."""

from functools import partial

from . import scan
from .comparison import REFERENCE
from .comparison import build as comparison
from .fit import EarlyStop, Schedule
from .mixers import SpatialAblation

DOUBLE_TARGETS = 400_000
TARGETS = 1_000_000
STOP = EarlyStop(patience=3, relative_rise=0.01)
SIZES = ("m", "l", "xl")


def schedule(*, targets=TARGETS):
    # Keep E2's warmup fraction and LR endpoints; scale the whole cosine to the budget.
    if type(targets) is not int or targets not in (DOUBLE_TARGETS, TARGETS):
        raise ValueError("Expected 400k or 1M training targets")
    steps = targets // REFERENCE.batch
    return Schedule(
        batch=REFERENCE.batch,
        updates=steps,
        warmup=steps // 50,
        log_every=500,
        recover_every=2_500,
        select_at=tuple(range(25_000, steps + 1, 25_000)),
    )


def build(size, *, history=4):
    if size == "m":
        return comparison("faft-zero", history=history)
    if size not in SIZES:
        raise ValueError("Expected FAFT zero-shift size m, l or xl")
    model = comparison("large" if size == "l" else "xl", history=history)
    for i, block in enumerate(model.blocks):
        model.blocks[i] = SpatialAblation(block, "faft-zero")
    model.variant = "faft-zero"
    return model


def launch(root, dest, revision, publish, guard, *, size, targets=TARGETS):
    if size not in SIZES:
        raise ValueError("Unknown big run")
    return scan.launch(
        root,
        dest,
        revision,
        publish,
        guard,
        setting=REFERENCE,
        factory=partial(build, size),
        plan=schedule(targets=targets),
        early_stop=STOP,
    )
