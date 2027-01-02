"""Verify projection controls, starting packets and clocks before reuse."""

from pathlib import Path

from gyrofluid import inputs
from gyrofluid.inner import audit
from gyrofluid.projected import panel, reduce, run
from gyrofluid.spatial.score import require


def archive(root, prior, inner, buffer, node, flux, drift, slope, twist, project):
    inputs.guard(project, Path(__file__).parent)
    _, _, live = panel.archive(root, prior, inner, buffer, node, flux, drift, slope, twist)
    out, packet, receipts = audit.checked(
        project, reduce.REV, reduce.PIN, run.PANEL, live, layout=run.layout
    )
    require(all(r["exit"] == 0 for r in receipts.values()), "missing projection controls")
    return out, packet
