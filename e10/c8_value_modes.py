"""Reduce E10-C8-V's subsequent circular-filter and quadrature tests."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import exports

from . import c8_head_report as prior
from . import c8_heads as hd
from . import c8_value_report as report
from . import c8_value_spectral as ring
from . import c8_values as v
from .c8 import require


def summarize(folder):
    p = folder / "spectral"
    meta = json.loads((p / "done.json").read_bytes())
    require(
        tuple(meta["positions"]) == ring.POSITIONS
        and tuple(meta["rules"]) == ring.RULES
        and meta["fit"] == exports.digest(folder / "pilot/done.json"),
        "Different ring setup",
    )
    rows = [row for _, _, row in hd.records(p, "heads", ring.POSITIONS)]

    def pool(key):
        return (
            np.stack([r[key] for r in rows])
            .reshape(16, len(ring.POSITIONS), *rows[0][key].shape)
            .sum(1)
        )

    results, _ = report.scores(pool("scores"), pool("base"), "ring", ring.RULES)
    error = pool("sse")
    explained = 1 - error / error[:, :, :1]
    for i, r in enumerate(results):
        for k, name in enumerate(v.TARGETS):
            r.update(report.describe(name, explained[:, k, i, 0]))
            r.update(report.describe(name + "_pc12", explained[:, k, i, 1]))
    phases = []
    raw = pool("phase")
    for i, signal in enumerate(v.TARGETS):
        g = raw[:, i]
        # Double the positive frequencies other than Nyquist to include conjugates.
        power = g[:, :, :2].sum(-1)
        power[:, 1:-1] *= 2
        power /= power.sum(1, keepdims=True)
        for k in range(1, ring.MODES):
            a, b, real, imag = g[:, k].T
            coh = (real + 1j * imag) / np.sqrt(a * b)
            require(np.isfinite(coh).all() and (abs(coh) <= 1 + 1e-10).all(), "Invalid phase")
            phases.append(
                {
                    "signal": signal,
                    "mode": k,
                    **report.describe("power", power[:, k]),
                    **report.describe("coherence", abs(coh)),
                    **report.describe("real", coh.real),
                    **report.describe("imag", coh.imag),
                    "mean_phase_deg": float(np.angle(coh.mean(), deg=True)),
                }
            )
    return results, phases, max(float(row["direct"]) for row in rows)


def main(folder, out):
    rows, phase, err = summarize(folder)
    prior.dump(out, "ring", rows)
    prior.dump(out, "phase", phase)
    print("max direct RMS", err)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "out"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
