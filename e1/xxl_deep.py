"""E5: one 12-block XXL fit, eight physical examples over eight H100s, relative L2."""

import hashlib
import math
import sys
from dataclasses import replace
from functools import partial

import torch

import xxl_norms
from forecast import e5 as reference
from forecast.mixers import SpatialAblation
from forecast.model import AxialT

RUN = "xxl-d12-relative-b8"
SIZE = "xxl-d12"
RUNS = {RUN: (SIZE, 3_200_000)}
DEVICES = {RUN: tuple(range(8))}
PARAMETERS = {SIZE: 191_632_456}
STOP = reference.STOP
OBJECTIVE = "relative"
DETERMINISTIC = True


def schedule(run):
    if run != RUN:
        raise ValueError("Expected the deep XXL schedule")
    base = reference.schedule("xxl-1.6m")
    return replace(base, batch=8, peak_lr=base.peak_lr * math.sqrt(2))


def rank_slice(run, rank):
    if run != RUN or type(rank) is not int or rank not in DEVICES[RUN]:
        raise ValueError("Expected one of eight deep XXL ranks")
    return slice(rank, rank + 1)


def build(size):
    if size != SIZE:
        raise ValueError("Expected 12-block XXL")
    model = AxialT(width=1024, heads=32, depth=12, history=4)
    for i, block in enumerate(model.blocks):
        model.blocks[i] = SpatialAblation(block, "faft-zero")
    model.variant = "faft-zero"
    return model


def initial_digests():
    """Independent CPU fingerprints in the locked worker environment before torchrun.

    Also reconstruct the original six-block initialization as a known-answer check.
    No training data, device allocation, optimizer or inherited RNG state.
    """
    digests = {}
    with torch.random.fork_rng(devices=[]):
        for size, factory in (("xxl", reference.build), (SIZE, build)):
            torch.random.default_generator.manual_seed(schedule(RUN).seed)
            digest = hashlib.sha256()
            for param in factory(size).parameters():
                digest.update(param.detach().numpy().tobytes())
            digests[size] = digest.hexdigest()
    return digests


def bind():
    """Bind only in a dedicated process; the evaluation routes remain standardized MSE."""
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
