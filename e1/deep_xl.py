"""E5: 12-block FAFT at the six-block XXL parameter budget, C8 startup, B8."""

import hashlib
import sys
from dataclasses import asdict, dataclass

import torch
from torch import nn

import xl_start
from forecast import e5 as reference
from forecast import model, relative
from forecast.mixers import SpatialAblation

SIZE = "deep-xl"
MSE, REL = "dxl-mse", "dxl-relative"
LOSSES = {MSE: "mse", REL: relative.NAME}
RUNS = {run: (SIZE, 3_200_000) for run in LOSSES}
DEVICES = {MSE: (0, 1, 2, 3), REL: (4, 5, 6, 7)}
PARAMETERS = {SIZE: 96_005_032}
WIDTH, HEADS, DEPTH, MLP = 736, 23, 12, 2656
STOP = reference.STOP
DETERMINISTIC = True


@dataclass(frozen=True)
class Plan(xl_start.Plan):
    mlp_width: int = MLP


def schedule(run):
    if run not in RUNS:
        raise ValueError("Unknown Deep XL fit")
    return Plan(**asdict(xl_start.schedule("xl-c8-boost")))


def rank_slice(run, rank):
    if run not in RUNS or type(rank) is not int or rank not in range(4):
        raise ValueError("Expected one of four Deep XL ranks")
    return slice(2 * rank, 2 * rank + 2)


def build(size):
    if size != SIZE:
        raise ValueError("Expected 12-block Deep XL")
    net = model.AxialT(width=WIDTH, heads=HEADS, depth=DEPTH, history=8)
    for i, block in enumerate(net.blocks):
        block.mlp = nn.Sequential(nn.Linear(WIDTH, MLP), nn.GELU(), nn.Linear(MLP, WIDTH))
        net.blocks[i] = SpatialAblation(block, "faft-zero")
    net.variant = "faft-zero"
    return net


def initial_digests():
    """Known-answer XXL control and independent Deep XL fingerprint on the worker CPU."""
    result = {}
    with torch.random.fork_rng(devices=[]):
        for size, factory in (("xxl", reference.build), (SIZE, build)):
            torch.random.default_generator.manual_seed(schedule(MSE).seed)
            net = factory(size)
            digest = hashlib.sha256()
            for p in net.parameters():
                digest.update(p.detach().numpy().tobytes())
            result[size] = digest.hexdigest()
    return result


class Lane:
    """One loss per process. Reject a rank entering the other schedule."""

    RUNS = RUNS
    DEVICES = DEVICES
    PARAMETERS = PARAMETERS
    DETERMINISTIC = DETERMINISTIC
    STOP = STOP
    build = staticmethod(build)
    rank_slice = staticmethod(rank_slice)

    def __init__(self, run):
        if run not in RUNS:
            raise ValueError("Unknown Deep XL fit")
        self.run = run
        self.OBJECTIVE = LOSSES[run]
        self.loss = model.rollout_loss if run == MSE else relative.one_step

    def schedule(self, run):
        if run != self.run:
            raise ValueError("Wrong Deep XL loss")
        return schedule(run)


def bind(run=None):
    """Controller needs both artifact lists; only a named rank can run a fit."""
    from forecast import e5_probe, e5_run, training

    callers = (e5_probe, e5_run, training)
    if any(module.e5 is not reference for module in (e5_probe, e5_run)) or any(
        module.rollout_loss is not model.rollout_loss for module in callers
    ):
        raise ValueError("Unexpected configuration or already bound")
    if run is None:
        e5_probe.e5 = e5_run.e5 = sys.modules[__name__]
        return
    lane = Lane(run)
    e5_probe.e5 = e5_run.e5 = lane
    for module in callers:
        module.rollout_loss = lane.loss
