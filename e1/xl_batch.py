"""E5 XL: compare B4 and B8 at matched optimizer steps using the C objective."""

import math
import sys
from dataclasses import replace
from functools import partial

import xxl_norms
from forecast import e5 as reference

B4 = "xl-relative-b4"
B8 = "xl-relative-b8"
RUNS = {B4: ("xl", 1_600_000), B8: ("xl", 3_200_000)}
DEVICES = {B4: (0, 1, 2, 3), B8: (4, 5, 6, 7)}
PARAMETERS = {"xl": reference.PARAMETERS["xl"]}
STOP = reference.STOP
OBJECTIVE = "relative"


def schedule(run):
    if run not in RUNS:
        raise ValueError("Unknown XL batch schedule")
    plan = reference.schedule("xl-1.6m")
    if run == B4:
        return plan
    return replace(plan, batch=8, peak_lr=math.sqrt(2) * plan.peak_lr)


def rank_slice(run, rank):
    plan = schedule(run)
    world = len(DEVICES[run])
    if type(rank) is not int or rank not in range(world) or plan.batch % world:
        raise ValueError("Invalid XL rank or group size")
    local = plan.batch // world
    return slice(rank * local, (rank + 1) * local)


def build(size):
    if size != "xl":
        raise ValueError("Expected six-block XL")
    return reference.build(size)


def bind():
    """One process per rank. Change training only; evaluation still measures MSE."""
    from forecast import e5_probe, e5_run, model, training

    callers = (e5_probe, e5_run, training)
    if any(module.e5 is not reference for module in (e5_probe, e5_run)) or any(
        module.rollout_loss is not model.rollout_loss for module in callers
    ):
        raise ValueError("Unexpected configuration or already bound")
    loss = partial(xxl_norms.one_step, OBJECTIVE)
    e5_probe.e5 = e5_run.e5 = sys.modules[__name__]
    for module in callers:
        module.rollout_loss = loss
