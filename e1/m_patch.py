"""E5: remove spatial patching along x, then y, then z; C4 B8 MSE throughout."""

import hashlib

import torch

import xl_start
from forecast import e5 as reference
from forecast import model
from forecast.patches import PatchM

PATCHES = {"m222": (2, 2, 2), "m122": (1, 2, 2), "m112": (1, 1, 2), "m111": (1, 1, 1)}
PARAMETERS = {"m222": 3_615_240, "m122": 3_596_388, "m112": 3_808_722, "m111": 3_804_681}
NATIVE = ("m111",)
LADDER = ("m222", "m122", "m112")
STOP = reference.STOP
RUNS = {name: (name, 3_200_000) for name in PATCHES}


def schedule(run):
    if run not in PATCHES:
        raise ValueError("Unknown M patch variant")
    return xl_start.schedule("xl-c4-boost")


def rank_slice(run, rank):
    if run not in PATCHES or type(rank) is not int or rank not in range(8):
        raise ValueError("Expected an eight-rank M fit")
    return slice(rank, rank + 1)


def build(size):
    if size not in PATCHES:
        raise ValueError("Unknown M patch variant")
    return PatchM(PATCHES[size])


class Panel:
    """One of two fixed rosters; the ladder uses all ranks for each fit in order."""

    PATCHES = PATCHES
    PARAMETERS = PARAMETERS
    DETERMINISTIC = True
    SEQUENTIAL = True
    OBJECTIVE = "mse"
    STOP = STOP
    rank_slice = staticmethod(rank_slice)

    def __init__(self, names):
        if tuple(names) not in (NATIVE, LADDER):
            raise ValueError("Unknown patch roster or order")
        self.RUNS = {name: RUNS[name] for name in names}
        self.DEVICES = dict.fromkeys(names, tuple(range(8)))

    def schedule(self, run):
        if run not in self.RUNS:
            raise ValueError("Unassigned fit")
        return schedule(run)

    def build(self, size):
        if size not in self.RUNS:
            raise ValueError("Unassigned model")
        return build(size)

    def initial_digests(self):
        result = {}
        with torch.random.fork_rng(devices=[]):
            for name in ("xxl", *self.RUNS):
                torch.random.default_generator.manual_seed(17)
                net = reference.build(name) if name == "xxl" else self.build(name)
                h = hashlib.sha256()
                for p in net.parameters():
                    h.update(p.detach().numpy().tobytes())
                result[name] = h.hexdigest()
                del net
        return result

    def bind(self):
        from forecast import e5_probe, e5_run, training

        if (
            e5_probe.e5 is not reference
            or e5_run.e5 is not reference
            or any(
                module.rollout_loss is not model.rollout_loss
                for module in (training, e5_probe, e5_run)
            )
        ):
            raise ValueError("Expected standard MSE; already bound or loss changed")
        e5_probe.e5 = e5_run.e5 = self
