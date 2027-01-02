"""E5 XXL-D: independent eight-rank fits at the full and half mo-d budgets."""

import json
from dataclasses import replace
from pathlib import Path

import m_overlap
import m_pair
import m_patch
from forecast import e5, e5_inputs, patches
from forecast.realizability import WEIGHT, Realizability

RUNS = ("xxd-32", "xxd-16")
WEIGHTS = dict.fromkeys(RUNS, WEIGHT)
PARAMETERS = dict.fromkeys(RUNS, e5.PARAMETERS["xxl"])
LOSSES = dict.fromkeys(RUNS, m_overlap.LOSSES[m_overlap.D])


def _check_run(run):
    if run not in RUNS:
        raise ValueError("Unknown E5 XXL-D run")


def grid(run):
    _check_run(run)
    return m_overlap.grid(m_overlap.D)


def schedule(run):
    _check_run(run)
    plan = m_overlap.schedule(m_overlap.D)
    if run == "xxd-32":
        return plan
    return replace(
        plan,
        updates=200_000,
        warmup=4_000,
        select_at=tuple(range(50_000, 200_001, 50_000)),
    )


def policy(run):
    _check_run(run)
    return m_overlap.policy(m_overlap.D)


def build(run):
    tokens = grid(run)
    net = e5.build("xxl")
    net.patch = patches.PATCH
    net.tokens = tokens
    net.stripe_diagnostics = True
    return net


class Panel(m_pair.Panel):
    """One fit per node, one physical B8 example per rank."""

    PARAMETERS = PARAMETERS
    PATCHES = dict.fromkeys(RUNS, patches.PATCH)
    LOSSES = LOSSES
    SEQUENTIAL = True

    def __init__(self, run):
        plan = schedule(run)
        self.groups = ((run,),)
        self.RUNS = {run: (run, plan.updates * plan.batch)}
        self.DEVICES = {run: tuple(range(8))}
        self.lane = None

    def schedule(self, run):
        if run not in self.RUNS:
            raise ValueError("Wrong run for process")
        return schedule(run)

    def build(self, size):
        self.schedule(size)
        return build(size)

    def bind(self, run=None, *, scales_path=Path("cache/scales.json")):
        if run is None:
            m_patch.Panel.bind(self)
            return

        from forecast import e5_probe, e5_run, training

        self.schedule(run)
        scales = e5_inputs.restore_scales(json.loads(scales_path.read_bytes()))
        if scales.panel != "train220" or len(scales.markers) != 220:
            raise ValueError("Unverified training scales")
        loss = Realizability(scales, weight=WEIGHTS[run])
        contract = policy(run)
        if loss.policy() != contract["penalty"]:
            raise ValueError("Realizability policy mismatch")
        m_patch.Panel.bind(self)
        self.lane = run
        self.OBJECTIVE = LOSSES[run]
        self.OVERLAP_POLICY = contract
        for module in (training, e5_probe, e5_run):
            module.rollout_loss = loss
