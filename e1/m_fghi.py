"""E5: four concurrent two-rank M222 one-step objectives, one immutable calibration."""

import hashlib
import json
import re
from pathlib import Path

import m_patch
from forecast import e5_inputs

RUNS = ("mf-f", "mf-g", "mf-h", "mf-i")
LOSSES = dict(
    zip(RUNS, ("relative", "radial-mse", "mse+temperature-variance", "mse+ion-heat"), strict=True)
)
DEVICES = {name: (2 * i, 2 * i + 1) for i, name in enumerate(RUNS)}
PARAMETERS = dict.fromkeys(RUNS, m_patch.PARAMETERS["m222"])


def schedule(run):
    if run not in RUNS:
        raise ValueError("Unknown M222 objective")
    return m_patch.schedule("m222")


def policy(run, info, digest):
    from forecast import fghi

    schedule(run)
    if fghi.RUNS != RUNS or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Wrong objective roster or digest")
    fghi.validate(info)
    return {
        "objective": LOSSES[run],
        "calibration_sha256": digest,
        "loss": fghi.policy(run, info),
    }


class Panel(m_patch.Panel):
    """The parent registers the panel. Each rank independently binds its lane once."""

    PARAMETERS = PARAMETERS
    DEVICES = DEVICES
    PATCHES = dict.fromkeys(RUNS, m_patch.PATCHES["m222"])
    LOSSES = LOSSES
    SEQUENTIAL = False

    def __init__(self):
        self.groups = (RUNS,)
        self.RUNS = {name: (name, 3_200_000) for name in RUNS}
        self.lane = None

    def schedule(self, run):
        if self.lane is not None and run != self.lane:
            raise ValueError("Wrong objective lane")
        return schedule(run)

    def build(self, size):
        self.schedule(size)
        return m_patch.build("m222")

    def rank_slice(self, run, rank):
        self.schedule(run)
        if type(rank) is not int or rank not in (0, 1):
            raise ValueError("Expected local rank 0 or 1")
        return slice(4 * rank, 4 * (rank + 1))

    def bind(self, run=None, *, work=Path(".")):
        if run is None:
            super().bind()
            return

        from forecast import e5_probe, e5_run, fghi, training

        self.schedule(run)
        scales = e5_inputs.restore_scales(json.loads((work / "cache/scales.json").read_bytes()))
        if scales.panel != "train220" or len(scales.markers) != 220:
            raise ValueError("Wrong training panel")
        raw = (work / "fghi.json").read_bytes()
        info = json.loads(raw)
        contract = policy(run, info, hashlib.sha256(raw).hexdigest())
        objective = fghi.Objective(run, scales, info)
        super().bind()
        self.lane = run
        self.OBJECTIVE = LOSSES[run]
        self.FGHI_POLICY = contract
        for module in (training, e5_probe, e5_run):
            module.rollout_loss = objective
