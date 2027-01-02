"""E5 scale: six-block L and XL with the M mo-d schedule, patching and objective."""

import json
from pathlib import Path

import m_overlap
import m_pair
import m_patch
from forecast import big, e5_inputs, patches
from forecast.realizability import WEIGHT, Realizability

RUNS = ("scale-l", "scale-xl")
WEIGHTS = dict.fromkeys(RUNS, WEIGHT)
PARAMETERS = {"scale-l": 9_711_752, "scale-xl": 28_049_704}
LOSSES = dict.fromkeys(RUNS, m_overlap.LOSSES[m_overlap.D])


def _check_run(run):
    if run not in RUNS:
        raise ValueError("Unknown E5 scale run")


def grid(run):
    _check_run(run)
    return m_overlap.grid(m_overlap.D)


def schedule(run):
    _check_run(run)
    return m_overlap.schedule(m_overlap.D)


def policy(run):
    _check_run(run)
    return m_overlap.policy(m_overlap.D)


def build(run):
    tokens = grid(run)
    net = big.build(run.removeprefix("scale-"), history=4)
    net.patch = patches.PATCH
    net.tokens = tokens
    net.stripe_diagnostics = True
    return net


class Panel(m_pair.Panel):
    """Two concurrent four-rank fits, or two ranks each for the disposable probe."""

    PARAMETERS = PARAMETERS
    PATCHES = dict.fromkeys(RUNS, patches.PATCH)
    LOSSES = LOSSES
    SEQUENTIAL = False

    def __init__(self, ranks=4):
        if type(ranks) is not int or ranks not in (2, 4):
            raise ValueError("Expected two or four ranks per fit")
        self.groups = (RUNS,)
        self.RUNS = {run: (run, 3_200_000) for run in RUNS}
        self.DEVICES = {run: tuple(range(4 * i, 4 * i + ranks)) for i, run in enumerate(RUNS)}
        self.lane = None

    def schedule(self, run):
        if self.lane not in (None, run):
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
