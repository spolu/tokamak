"""Package the local inference cache for private, offline viewing. Do not publish it."""

import argparse
import base64
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from forecast.data import FIELDS, GRID
from forecast.exports import digest

from .predict import CASES, HISTORY, PRIVATE, START, STEPS, VARIANT, guard

# Display factors only. Payloads contain native field units, not normalized errors.
LABELS = {
    "elc_M0": ("Electron density", 18, "m⁻³"),
    "ion_M0": ("Ion density", 18, "m⁻³"),
    "phi": ("Electrostatic potential", 0, "V"),
    "elc_M1": ("Electron M₁", 24, "m⁻² s⁻¹"),
    "ion_M1": ("Ion M₁", 23, "m⁻² s⁻¹"),
    "elc_M2par": ("Electron M₂ parallel", 32, "m⁻¹ s⁻²"),
    "ion_M2par": ("Ion M₂ parallel", 29, "m⁻¹ s⁻²"),
    "elc_M2perp": ("Electron M₂ perpendicular", 32, "m⁻¹ s⁻²"),
    "ion_M2perp": ("Ion M₂ perpendicular", 29, "m⁻¹ s⁻²"),
}
PLANES = tuple(range(GRID[2]))
MID = 8
HERE = Path(__file__).parent


def write(path, content):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        f.write(content)
    os.replace(f.name, path)


def arrays(data, case, expected):
    if (
        str(data["case"]) != case.sid
        or str(data["checkpoint"]) != expected
        or str(data["variant"]) != VARIANT
        or tuple(data["fields"]) != FIELDS
    ):
        raise ValueError("Wrong run, model or checkpoint")
    ids = data["frame"]
    times = data["time_s"]
    np.testing.assert_array_equal(ids, np.arange(START - HISTORY + 1, START + STEPS + 1))
    np.testing.assert_allclose(times, ids * 2e-6, rtol=0, atol=1e-7)
    mean = data["mean"].reshape(1, len(FIELDS), 1, 1, 1)
    std = data["std"].reshape(mean.shape)
    if not (std > 0).all():
        raise ValueError("Invalid scale")
    values = [data["obs"]]
    for key in ("free", "reset"):
        pred = data[key]
        if pred.shape != (STEPS, len(FIELDS), *GRID):
            raise ValueError("Invalid prediction shape")
        values.append((pred * std + mean).astype("<f4"))
    if values[0].shape != (STEPS + HISTORY, len(FIELDS), *GRID) or not all(
        np.isfinite(v).all() for v in values
    ):
        raise ValueError("Missing frame or nonfinite value")
    np.testing.assert_allclose(values[1][0], values[2][0], rtol=1e-6)
    return values, times * 1e6


def encode(values, channel, plane):
    # Time-major, y then x. Row 0 is the *bottom* edge, as in the native array.
    a = np.concatenate([v[:, channel, :, :, plane].transpose(0, 2, 1) for v in values])
    return base64.b64encode(a.astype("<f4", copy=False).tobytes()).decode("ascii")


def build(cases, expected):
    guard()
    if not cases or not all(c in CASES for c in cases):
        raise ValueError("Expected validation examples")
    folder = PRIVATE / "viewer"
    maps = folder / "maps"
    maps.mkdir(parents=True, exist_ok=True, mode=0o700)
    template = (
        (HERE / "viewer.html").read_text().replace("/*LOGIC*/", (HERE / "viewer.js").read_text())
    )
    if template.count("__EDDY_DATA__") != 1:
        raise ValueError("Missing viewer placeholder")
    cfg = {
        "cases": [],
        "fields": LABELS,
        "steps": STEPS,
        "start": START,
        "history": HISTORY,
        "middle": MID,
        "dims": GRID,
    }
    inline = {}
    for case in cases:
        guard()
        p = PRIVATE / "trajectories" / f"{case.sid}.npz"
        with np.load(p, allow_pickle=False) as data:
            vals, times = arrays(data, case, expected)
        cfg["cases"].append(
            {"id": case.sid, "k": case.kappa, "d": case.delta, "time": times.tolist()}
        )
        for name in LABELS:
            c = FIELDS.index(name)
            for z in PLANES:
                key = f"{case.sid}-{name}-{z}"
                payload = encode(vals, c, z)
                write(maps / (key + ".js"), f'window.receive("{key}","{payload}");\n')
                if z == MID:
                    inline[key] = payload
        print(case.sid, "packaged", flush=True)
    for file, embedded in [("index.html", {}), ("midplane.html", inline)]:
        meta = json.dumps(dict(**cfg, inline=embedded), allow_nan=False, separators=(",", ":"))
        write(folder / file, template.replace("__EDDY_DATA__", meta))
        print(folder / file, flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[c.sid for c in CASES])
    args = parser.parse_args()
    selected = [c for c in CASES if args.case is None or c.sid == args.case]
    build(selected, digest(PRIVATE / "faft-zero.pt"))


if __name__ == "__main__":
    main()
