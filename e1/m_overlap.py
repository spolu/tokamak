"""E5 M: radial overlap × moment realizability, plus an FCN3-style resampling control."""

import json
from pathlib import Path

import torch

import m_pair
import m_patch
from forecast import e5_inputs, model, patches
from forecast.conv_interp import ConvInterpM
from forecast.overlap import CLOSED, TOKENS, OverlapM
from forecast.realizability import WEIGHT, Realizability

C, D, E, FCN3 = "mo-c", "mo-d", "mo-e", "mo-fcn3"
CE = (C, E)
DF = (D, FCN3)
RUNS = (C, D, E, FCN3)
WEIGHT_PAIR = ("mr-010", "mr-030")
WEIGHTS = {"mr-010": 0.1, "mr-030": 0.3}
_PENALTY_WEIGHTS = {D: WEIGHT, E: WEIGHT, **WEIGHTS}
PARAMETERS = {C: 3_618_312, D: 3_615_240, E: 3_618_312, FCN3: 3_585_797}
PARAMETERS.update(dict.fromkeys(WEIGHT_PAIR, PARAMETERS[D]))
LOSSES = {k: "mse+realizability" if k in _PENALTY_WEIGHTS else "mse" for k in PARAMETERS}


def policy(run):
    if run in CE:
        io = {
            "name": "overlap",
            "kernel": [2, 2, 2],
            "stride": [1, 2, 2],
            "closed": CLOSED,
            "merge": "mean",
        }
    elif run == D or run in WEIGHT_PAIR:
        io = {"name": "patch", "kernel": [2, 2, 2], "stride": [2, 2, 2]}
    elif run == FCN3:
        io = {
            "name": "conv-interp",
            "kernel": [4, 4, 4],
            "stride": [2, 2, 2],
            "decoder": "cell-centered trilinear then grouped 3x3x3",
            "groups": 9,
        }
    else:
        raise ValueError("Unknown overlap run")
    penalty = None
    if run in _PENALTY_WEIGHTS:
        penalty = Realizability.policy() | {"weight": _PENALTY_WEIGHTS[run]}
    return {"codec": io, "penalty": penalty}


def schedule(run):
    if run not in PARAMETERS:
        raise ValueError("Unknown overlap run")
    return m_patch.schedule("m222")


def build(run):
    if run in CE:
        net = OverlapM()
        net.overlap_disagreement = disagreement
        return net
    if run == D or run in WEIGHT_PAIR:
        return m_patch.build("m222")
    if run == FCN3:
        return ConvInterpM()
    raise ValueError("Unknown overlap run")


def grid(run):
    if run not in PARAMETERS:
        raise ValueError("Unknown overlap run")
    return TOKENS if run in CE else (18, 12, 8)


class Panel(m_pair.Panel):
    """One host, two concurrent four-rank fits. No sequential fallback."""

    PARAMETERS = PARAMETERS
    PATCHES = dict.fromkeys(PARAMETERS, patches.PATCH)
    LOSSES = LOSSES
    SEQUENTIAL = False

    def __init__(self, names):
        names = tuple(names)
        if names not in (CE, DF, WEIGHT_PAIR):
            raise ValueError("Expected the assigned CE, D/FCN3 or realizability weight pair")
        self.groups = (names,)
        self.RUNS = {k: (k, 3_200_000) for k in names}
        self.DEVICES = dict(zip(names, (tuple(range(4)), tuple(range(4, 8))), strict=True))
        self.lane = None

    def schedule(self, run):
        if run not in self.RUNS or self.lane not in (None, run):
            raise ValueError("Wrong run for process")
        return schedule(run)

    def build(self, size):
        self.schedule(size)
        return build(size)

    def bind(self, run=None, *, scales_path=Path("cache/scales.json")):
        from forecast import e5_probe, e5_run, training

        if run is not None:
            self.schedule(run)
        loss = model.rollout_loss
        if run in _PENALTY_WEIGHTS:
            scales = e5_inputs.restore_scales(json.loads(scales_path.read_bytes()))
            if scales.panel != "train220" or len(scales.markers) != 220:
                raise ValueError("Unverified training scales")
            loss = Realizability(scales, weight=_PENALTY_WEIGHTS[run])
            if loss.policy() != policy(run)["penalty"]:
                raise ValueError("Realizability policy mismatch")
        m_patch.Panel.bind(self)
        if run is not None:
            self.lane = run
            self.OBJECTIVE = LOSSES[run]
            self.OVERLAP_POLICY = policy(run)
            for module in (training, e5_probe, e5_run):
                module.rollout_loss = loss


def disagreement(module, args, decoded):
    """Standardized RMS pair disagreement by field and shared radius before averaging."""
    pairs = patches.unpatchify(decoded).float().unflatten(-3, (-1, 2))
    if pairs.shape[-4:] != (34, 2, 24, 16):
        raise ValueError("Expected radial overlap decoder")
    differences = []
    for side in (pairs[..., :CLOSED, :, :, :], pairs[..., CLOSED:, :, :, :]):
        differences.append(side[..., :-1, 1, :, :] - side[..., 1:, 0, :, :])
    return torch.cat(differences, dim=-3).square().mean(dim=(-1, -2)).sqrt()
