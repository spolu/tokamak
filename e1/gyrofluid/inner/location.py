"""Post hoc spatial audit: where is the cold growing wave?"""

import csv
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.inner import audit, dynamics, run
from gyrofluid.kinetic.measure import SCALES
from gyrofluid.ladder.cases import MODES, verify
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import require


def characterize(a):
    modes, power, summary = dynamics.spectrum(a)
    p = abs(modes) ** 2
    p[:, :-1] *= 2
    np.testing.assert_allclose(p.mean(axis=(0, 2)), power, rtol=3e-15, atol=1.0e-30)
    total = p.sum()
    require(total > 0, "empty spectrum")

    def sector(block):
        x = block.sum((1, 2))
        z = block.sum((0, 1))
        scale = x.sum()
        if scale == 0:
            return {
                "x_peak": None,
                "x_share": None,
                "x01": None,
                "z_peak": None,
                "z_share": None,
                "z_ends": None,
            }
        return {
            "x_peak": int(x.argmax()),
            "x_share": x.max() / scale,
            "x01": x[:2].sum() / scale,
            "z_peak": int(z.argmax()),
            "z_share": z.max() / scale,
            "z_ends": (z[0] + z[-1]) / scale,
        }

    result = {
        "rms": summary["rms"],
        "peak": summary["peak"],
        "k4": power[3] / power.sum(),
        **sector(p),
    }
    result.update({"k4_" + k: v for k, v in sector(p[:, 3:4]).items()})
    return result


def measure(root, job, source, dest):
    inputs.guard(root, job, source, dest, Path(__file__).parent)
    _, _, base = response.checked(job, {audit.REV})
    with (source / "density.csv").open() as f:
        rows = list(csv.DictReader(f))
    out = []
    for sid in MODES:
        _, snaps = cases.load(root, sid, 24)
        _, (_, times, _), state, _ = verify(root, sid)
        for req in run.PANEL:
            if req[:2] != (sid, "cold"):
                continue
            label = dynamics.label(req)
            loc = base / run.name(req)
            inputs.guard(loc)
            den = np.fromfile(loc / "density.f64", "<f8").reshape(-1, 36, 16, 24).swapaxes(2, 3)
            for i, a in enumerate(den):
                if i <= 1:
                    time, dg = snaps[i]
                    b = dg[0, ..., 0]
                else:
                    time = times[i]
                    b = state(i)[0] / SCALES[0]
                (old,) = [
                    r
                    for r in rows
                    if all(str(v) == r[k] for k, v in label.items()) and int(r["frame"]) == i
                ]
                require(float(old["time_us"]) == time * 1e6, "location clock")
                model = characterize(a)
                ref = characterize(b)
                for prefix, s in [("", model), ("ref_", ref)]:
                    require(
                        s["peak"] == int(old[prefix + "peak"])
                        and s["rms"] == float(old[prefix + "rms"]),
                        "location state",
                    )
                    np.testing.assert_allclose(
                        s["x01"], float(old[prefix + "x01_share"]), atol=2e-15
                    )
                out.append(
                    label
                    | {"frame": i, "time_us": time * 1e6, "physical": old["physical"]}
                    | model
                    | {"ref_" + k: v for k, v in ref.items()}
                )
    response.output(dest, {"location": out})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
