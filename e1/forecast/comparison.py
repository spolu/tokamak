"""E1 width scan and E2 spatial ablations against the frozen C=4/B=4 baseline."""

from functools import partial

from . import scan
from .mixers import SpatialAblation
from .model import AxialT

REFERENCE = scan.Setting("context", 4)
WIDTHS = {"small": 96, "large": 320, "xl": 544}
MIXERS = ("local", "fno", "afno", "faft", "faft-zero")
JOBS = (*WIDTHS, *MIXERS)


def build(name, *, history=4):
    if name not in JOBS or history != REFERENCE.history:
        raise ValueError("Expected a new C=4 comparison model")
    width = WIDTHS.get(name, 192)
    model = AxialT(width=width, heads=width // 32, depth=6, history=history)
    if name in MIXERS:
        for i, block in enumerate(model.blocks):
            model.blocks[i] = SpatialAblation(block, name)
    # In particular FAFT and its zero-shift control have identical weight layouts.
    model.variant = name
    return model


def launch(root, dest, revision, publish, guard, *, name):
    if name not in JOBS:
        raise ValueError("Refuse to refit the reference or run unknown jobs")
    return scan.launch(
        root,
        dest,
        revision,
        publish,
        guard,
        setting=REFERENCE,
        factory=partial(build, name),
    )
