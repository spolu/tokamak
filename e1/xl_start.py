"""E5: cross XL history length with a two-window startup mixture at fixed B8."""

import sys
from dataclasses import asdict, dataclass

import xl_batch
from forecast import e5 as reference
from forecast import relative
from forecast.fit import Schedule
from forecast.mixers import SpatialAblation
from forecast.model import AxialT

CONTEXTS = {"xl-c4": 4, "xl-c8": 8}
RUNS = {size + "-" + tag: (size, 3_200_000) for size in CONTEXTS for tag in ("base", "boost")}
DEVICES = {name: (2 * i, 2 * i + 1) for i, name in enumerate(RUNS)}
PARAMETERS = dict.fromkeys(CONTEXTS, reference.PARAMETERS["xl"])
OBJECTIVE = relative.NAME
STOP = reference.STOP


@dataclass(frozen=True)
class Plan(Schedule):
    history: int = 4
    startup_mix: bool = False


def schedule(run):
    if run not in RUNS:
        raise ValueError("Unknown XL startup fit")
    return Plan(
        **asdict(xl_batch.schedule(xl_batch.B8)),
        history=CONTEXTS[RUNS[run][0]],
        startup_mix=run.endswith("-boost"),
    )


def rank_slice(run, rank):
    if run not in RUNS or type(rank) is not int or rank not in (0, 1):
        raise ValueError("Expected one of two XL ranks")
    return slice(4 * rank, 4 * rank + 4)


def build(size):
    if size not in CONTEXTS:
        raise ValueError("Expected C4 or C8 XL")
    model = AxialT(width=544, heads=17, depth=6, history=CONTEXTS[size])
    for i, block in enumerate(model.blocks):
        model.blocks[i] = SpatialAblation(block, "faft-zero")
    model.variant = "faft-zero"
    return model


def bind():
    """Called once per process before any probe or production update."""
    from forecast import e5_probe, e5_run, model, training

    callers = (e5_probe, e5_run, training)
    if any(module.e5 is not reference for module in (e5_probe, e5_run)) or any(
        module.rollout_loss is not model.rollout_loss for module in callers
    ):
        raise ValueError("Unexpected configuration or already bound")
    e5_probe.e5 = e5_run.e5 = sys.modules[__name__]
    for module in callers:
        module.rollout_loss = relative.one_step
