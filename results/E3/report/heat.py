"""Decompose electron conductive heat flux on the same Fig. 11 samples. No inference."""

import argparse
import csv
from pathlib import Path

import numpy as np
from forecast import data
from forecast.exports import REFERENCE, cohort, digest
from freerun import inputs, radial, setup

from e0 import floor, moment9
from e0.physics import EV

from .. import fig11

HERE = Path(__file__).parent


def components(plane):
    """Return the two physical RMS values and their signed, weighted correlation."""
    d = moment9.diagnostics(plane.fields, plane.exb, plane.grad_b)
    w = plane.weight
    t, g = (floor.centered(d[k], w) for k in ("Te", "Gammae"))
    st, sg = (np.sqrt(floor.average(x**2, w)) for x in (t, g))
    if not np.all((st > 0) & (sg > 0)):
        raise ValueError("Undefined heat-flux correlation")
    corr = floor.average((t / st[:, None]) * (g / sg[:, None]), w)
    return st, sg, corr


def export(receipts, predictions, evidence):
    setup.frozen()
    if digest(evidence / "complete.json") != fig11.RECEIPT:
        raise ValueError("Unknown replay panel")
    files = fig11.read(evidence / "complete.json")["files"]
    scales = inputs.prepare(receipts).scales.fields
    with (fig11.HERE / "fig11.csv").open() as stream:
        expected = {
            (r["run"], r["site"], r["window"]): float(r["value"])
            for r in csv.DictReader(stream)
            if r["site"] and r["metric"] == "Qe"
        }
    rows = []
    for case in cohort("validation"):
        root = receipts / case.prefix
        marker = inputs.inspect(receipts, case)[0]
        clock = data.clock(*(fig11.read(root / k / "index.json") for k in ("core", "extended")))
        c = fig11.replay(predictions / case.sid / "replay.npz", files, case, marker, *clock, scales)
        with (
            np.load(root / "core/geometry.npz", allow_pickle=False) as geo,
            np.load(root / REFERENCE, allow_pickle=False) as ref,
        ):
            if list(ref["ix"]) != list(fig11.SITES):
                raise ValueError("Radii changed")
            pred = radial.midplane(c, geo, ref["ix"])
            np.testing.assert_allclose(pred.weight, ref["weight"], rtol=1e-12, atol=0)
            observed = [
                radial.Plane(ref["moment9"][s], ref["exb_x"][s], ref["grad_b_x"], ref["weight"])
                for s in (slice(0, fig11.N), slice(fig11.N, 2 * fig11.N))
            ]
        for window, plane in zip("ABC", [*observed, pred], strict=True):
            st, sg, corr = components(plane)
            for i, site in enumerate(fig11.SITES.values()):
                heat = 1.5 * EV * st[i] * sg[i] * corr[i]
                target = expected.pop((case.sid, site, window))
                np.testing.assert_allclose(heat, target, rtol=1e-9, atol=0)
                rows.append(
                    {
                        "run": case.sid,
                        "site": site,
                        "window": window,
                        "Te_rms_eV": st[i],
                        "Gammae_rms_m-2_s-1": sg[i],
                        "Te_Gammae_corr": corr[i],
                        "Qe_W_m-2": heat,
                    }
                )
    if len(rows) != 144 or expected:
        raise ValueError("Incomplete panel")
    fig11.write(HERE / "heat.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("receipts", "predictions", "evidence"):
        parser.add_argument(arg, type=Path)
    export(**vars(parser.parse_args()))
