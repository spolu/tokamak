"""E5: concurrent four-rank M222 K/L fits with one frozen relative-L2 calibration."""

import hashlib
import json
import re
from pathlib import Path

import m_pair
import m_patch
from forecast import e5_inputs, e5_panel, kl, relative
from forecast.realizability import Realizability

RUNS = kl.RUNS
LOSSES = {"mk-k": "mse+relative+realizability", "mk-l": "relative+realizability"}
DEVICES = {"mk-k": (0, 1, 2, 3), "mk-l": (4, 5, 6, 7)}
PARAMETERS = dict.fromkeys(RUNS, m_patch.PARAMETERS["m222"])


def schedule(run):
    if run not in RUNS:
        raise ValueError("Unknown M222 objective")
    return m_patch.schedule("m222")


def policy(run, info, digest):
    schedule(run)
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Wrong calibration digest")
    kl.validate(info)
    penalty = Realizability.policy()
    del penalty["base"]  # The historical MSE base does not describe K/L.
    return {
        "objective": LOSSES[run],
        "calibration_sha256": digest,
        "alpha": kl.ALPHA[run],
        "coefficient": info["coefficient"],
        "epsilon": relative.EPS,
        "penalty": penalty,
    }


class Panel(m_pair.Panel):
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

    def bind(self, run=None, *, work=Path(".")):
        if run is None:
            super().bind()
            return

        from forecast import e5_probe, e5_run, training

        self.schedule(run)
        scales = e5_inputs.restore_scales(json.loads((work / "cache/scales.json").read_bytes()))
        if scales.panel != "train220" or len(scales.markers) != e5_panel.TRAIN:
            raise ValueError("Wrong training panel")
        raw = (work / "kl.json").read_bytes()
        info = json.loads(raw)
        contract = policy(run, info, hashlib.sha256(raw).hexdigest())
        objective = kl.Objective(run, scales, info)
        super().bind()
        self.lane = run
        self.OBJECTIVE = LOSSES[run]
        self.KL_POLICY = contract
        for module in (training, e5_probe, e5_run):
            module.rollout_loss = objective
