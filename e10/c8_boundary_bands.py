"""E10-C8-B: post-hoc harmonic deletions and exact complex-error accounting."""

import argparse
from pathlib import Path

import numpy as np

from . import c8_boundary as b
from . import c8_drift as d
from . import c8_scan_check as check
from .c8 import require
from .c8_head_report import dump


def measure(x, grid, geo, params):
    z = np.stack([d.density24(d.native_density(f))[:6] for f in x[8:]])
    direct_v, coeff = check.direct(x[8:, b.src.COLS], geo)
    coeff = coeff[:, :6]
    np.testing.assert_allclose(z.swapaxes(-1, -2), coeff @ check.BASIS, atol=1e-12)
    v = np.stack([d.profiles(f, grid)[0] for f in x[8:-1]])
    shifts = b.r.steps(v, params)[:, :, :6][:, [1, 2, 4]].swapaxes(0, 1)
    speeds = b.r.steps(direct_v[:-1], params)[:, :, :6][:, [1, 2, 4]].swapaxes(0, 1)
    full = np.ones(12, bool)
    retain = {
        "full": full,
        **{f"remove{k}": check.K != k for k in range(1, 13)},
        "through4": check.K <= 4,
        "through5": check.K <= 5,
    }
    losses = {}
    for key, keep in retain.items():
        mask = np.zeros(24)
        mask[1:13] = keep
        filtered = np.fft.ifft(np.fft.fft(z, axis=2) * mask[:, None], axis=2)
        pred = d.shift(filtered[None, :-1], 2 * shifts)
        target = filtered[1:]
        require((abs(pred) > 0).all() and (abs(filtered) > 0).all(), "Undefined phase")
        loss = (
            abs(filtered[:-1]) * abs(target) * abs(pred / abs(pred) - target / abs(target)) ** 2 / 2
        ).sum((1, 2, 3, 4))
        reference = check.spatial(coeff[:-1] * keep, coeff[1:] * keep, speeds).sum(1)
        np.testing.assert_allclose(loss, reference, rtol=1e-10)
        losses[key] = loss
    gain = 1 - losses["full"][2] / losses["full"][0]
    bands = []
    for key, (measured, legacy, half) in losses.items():
        bands.append(
            {
                "band": key,
                "half_vs_E": 1 - half / measured,
                "half_vs_legacy": 1 - half / legacy,
                "gain_shift": 1 - half / measured - gain,
                "both": int(half < min(measured, legacy)),
            }
        )
    moved = d.shift(z[None, :-1], 2 * shifts[[0, 2]])
    error = moved - z[None, 1:]
    power = (abs(np.fft.fft(error, axis=-2, norm="ortho")) ** 2).sum((1, 2, 4))[:, 1:13]
    np.testing.assert_allclose(power.sum(1), (abs(error) ** 2).sum((1, 2, 3, 4)), rtol=1e-12)
    angle = speeds[[0, 2], ..., None] * np.pi / 6 * check.K
    multiplier = np.exp(-1j * angle)
    multiplier[..., -1] = multiplier[..., -1].real
    direct = 24 * (abs(coeff[:-1] * multiplier - coeff[1:]) ** 2).sum((1, 2, 3))
    np.testing.assert_allclose(power, direct, rtol=1e-10, atol=1e-12)
    raw = (abs(coeff[:-1]) ** 2).sum((0, 1, 2))
    return bands, [
        {
            "mode": k + 1,
            "origin_power": raw[k] / raw.sum(),
            "E_error": power[0, k] / power[0].sum(),
            "half_error": power[1, k] / power[0].sum(),
            "saved": (power[0, k] - power[1, k]) / power[0].sum(),
        }
        for k in range(12)
    ]


def run(root, folder, out):
    b.guard(root, folder, out)
    params = b.r.controls(folder)
    result = {"bands": [], "complex": []}
    for arm, _, grid, geo, x, _ in b.branches(root, folder):
        for name, rows in zip(result, measure(x, grid, geo, params), strict=True):
            result[name].extend({"arm": arm, **r} for r in rows)
    require(len(result["complex"]) == 72, "Incomplete spectra")
    b.guard(root, folder, out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, rows in result.items():
        dump(out, name, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
