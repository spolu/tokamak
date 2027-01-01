"""Recover exactly the four earlier B inputs, including clocks. No artificial probes."""

from pathlib import Path

from gyrofluid import inputs
from gyrofluid.buffer import reduce
from gyrofluid.inner import panel as original
from gyrofluid.node import run
from gyrofluid.spatial.score import require


def prepare(root, prior, inner, buffer):
    inputs.guard(root, prior, inner, buffer, Path(__file__).parent)
    _, data, receipts = reduce.archive(root, prior, inner, buffer)
    plan = {(*j, "B", s) for j in run.STARTS for s in (1000, 2000)}
    require(
        plan == {r for r in receipts if r[3] == "B"}
        and all(receipts[r]["exit"] == 3 for r in plan),
        "previous autonomous controls",
    )
    files = {str(f): data[str(f)] for j in run.STARTS for f in run.paths(j)}
    require(len(files) == 10 and files == original.prepare(root, prior), "changed origin")
    for start in run.STARTS:
        run.clocks(start, files[str(run.paths(start)[2])])
    return files
