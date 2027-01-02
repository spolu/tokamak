"""Use only the original NT radial start. No trajectory outputs in the worker inputs."""

from pathlib import Path

from gyrofluid import inputs
from gyrofluid.flux import run
from gyrofluid.inner import audit
from gyrofluid.node import panel, reduce
from gyrofluid.node import run as prior_run
from gyrofluid.spatial.score import require


def archive(root, prior, inner, buffer, node):
    inputs.guard(root, prior, inner, buffer, node, Path(__file__).parent)
    live = panel.prepare(root, prior, inner, buffer)
    folder, files, receipts = audit.checked(node, reduce.REV, reduce.PIN, prior_run.PANEL, live)
    first = run.STARTS[0]
    for sub in (1000, 2000):
        old = (*first, "N", sub)
        require(receipts[old]["exit"] == 0, "missing reference run")
    selected = {str(f): files[str(f)] for f in run.paths(first)}
    run.clocks(first, selected[str(run.paths(first)[2])])
    return folder, selected
