"""E5: the three approved configurations. No data admission, GPU allocation or training."""

from . import big, startup
from .fit import Schedule
from .mixers import SpatialAblation
from .model import AxialT

RUNS = {
    "xl-1.6m": ("xl", 1_600_000),
    "xl-3.2m": ("xl", 3_200_000),
    "xxl-1.6m": ("xxl", 1_600_000),
}
# Three separate process groups. These are physical ordinals before CUDA_VISIBLE_DEVICES.
DEVICES = {
    "xl-1.6m": (0, 1),
    "xl-3.2m": (2, 3),
    "xxl-1.6m": (4, 5, 6, 7),
}
PARAMETERS = {"xl": 28_049_704, "xxl": 95_958_088}
STOP = big.STOP


def rank_slice(run, rank):
    """Slice a shared, ordered four-target draw by group-local rank, not physical GPU ID."""
    world = len(DEVICES[run])
    if type(rank) is not int or not 0 <= rank < world or startup.BATCH % world:
        raise ValueError("Invalid E5 rank or group size")
    local = startup.BATCH // world
    return slice(rank * local, (rank + 1) * local)


def schedule(run):
    _, targets = RUNS[run]
    steps = targets // startup.BATCH
    return Schedule(
        batch=startup.BATCH,
        updates=steps,
        warmup=steps // 50,
        log_every=500,
        recover_every=10_000,
        select_at=tuple(range(50_000, steps + 1, 50_000)),
    )


def build(size):
    if size == "xl":
        return big.build("xl", history=4)
    if size != "xxl":
        raise ValueError("Expected XL or XXL")
    model = AxialT(width=1024, heads=32, depth=6, history=4)
    for i, block in enumerate(model.blocks):
        model.blocks[i] = SpatialAblation(block, "faft-zero")
    model.variant = "faft-zero"
    return model
