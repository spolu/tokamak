"""E5 follow-up: a fresh XXL schedule with 1M draws and two ranks, never a resumed fit."""

import sys
from dataclasses import replace

from forecast import e5 as reference

RUN = "xxl-1m"
RUNS = {RUN: ("xxl", 1_000_000)}
DEVICES = {RUN: (0, 1)}
PARAMETERS = {"xxl": reference.PARAMETERS["xxl"]}
STOP = reference.STOP


def schedule(run):
    if run != RUN:
        raise ValueError("Expected the short XXL schedule")
    base = reference.schedule("xxl-1.6m")
    return replace(
        base,
        updates=250_000,
        warmup=5_000,
        select_at=tuple(range(50_000, 250_001, 50_000)),
    )


def rank_slice(run, rank):
    if run != RUN:
        raise ValueError("Wrong schedule")
    return reference.rank_slice("xl-1.6m", rank)


def build(size):
    if size != "xxl":
        raise ValueError("Only XXL")
    return reference.build(size)


def bind():
    """Bind the unmodified E5 runner and probe in a dedicated one-fit process only."""
    from forecast import e5_probe, e5_run

    config = sys.modules[__name__]
    if any(module.e5 not in (reference, config) for module in (e5_probe, e5_run)):
        raise RuntimeError("Unexpected configuration")
    e5_probe.e5 = e5_run.e5 = config
