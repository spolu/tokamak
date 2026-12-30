"""Second M ladder layout: two fresh B8 fits on four GPUs each, then one on eight."""

import math

import m_patch


class Panel(m_patch.Panel):
    groups = (("m222", "m122"), ("m112",))

    def __init__(self):
        super().__init__(m_patch.LADDER)
        self.DEVICES = {
            "m222": (0, 1, 2, 3),
            "m122": (4, 5, 6, 7),
            "m112": tuple(range(8)),
        }

    def rank_slice(self, run, rank):
        batch = self.schedule(run).batch
        world = len(self.DEVICES[run])
        if type(rank) is not int or rank not in range(world) or batch != 8 or batch % world:
            raise ValueError("Expected contiguous physical B8 slices")
        local = batch // world
        return slice(rank * local, (rank + 1) * local)

    def bind(self, run=None):
        if run is not None:
            self.schedule(run)
            self.SEQUENTIAL = run == "m112"
        super().bind()


def budget(lanes):
    """Hours for each stage including replay. Never sum the concurrent optimizers."""
    if set(lanes) != set(m_patch.LADDER) or not all(
        math.isfinite(h) and h > 0 for h in lanes.values()
    ):
        raise ValueError("Invalid M timings")
    # Keep both replay allowances even if the pair overlaps; one shared setup allowance.
    return (max(lanes["m222"], lanes["m122"]) + 2 * 0.75 + 0.5, lanes["m112"] + 0.75)
