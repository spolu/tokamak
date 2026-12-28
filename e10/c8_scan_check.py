"""E10-C8-R: native difference stencils, direct Fourier synthesis and angular scoring."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import e5_panel, exports

from e0.physics import CHARGE, MASS

from . import c8_identify_check as pair
from . import c8_phase as ph
from . import c8_scan as r
from . import c8_scan_inputs as src
from .c8 import require

K = np.arange(1, 13)
# Positive modes, no DC. Combine both Nyquist endpoints only after translation.
BASIS = np.exp(2j * np.pi * np.outer(K, np.arange(24)) / 24)


def avg(a):
    return sum(a[..., i::2, j::2] for i in range(2) for j in range(2)) / 4


def direct(x, geo):
    n = x[:, :2].astype(float).sum(axis=1) / 2e19
    z = avg(np.moveaxis(n, 2, 1)).transpose(0, 2, 3, 1) @ BASIS.conj().T / 12
    z[..., -1] = z[..., -1].real / 2
    density = x[:, :2].astype(float).sum(3)
    factors = np.array([MASS[s] / (2 * CHARGE[s]) for s in ("elc", "ion")])
    pressure = x[:, 2:4].astype(float).sum(3) * factors[None, :, None, None]
    f = geo["b_i"][2] / geo["jacobgeo"] / geo["bmag"]
    dx = (geo["x"][-1] - geo["x"][0]) / 36
    unit = 12 * 2e-6 / (geo["y"][-1] - geo["y"][0])
    upper = np.minimum(np.arange(36) + 1, 35)
    lower = np.maximum(np.arange(36) - 1, 0)
    distance = (upper - lower) * dx
    phi = x[:, 4].astype(float)
    electric = ((phi[:, upper] - phi[:, lower]) * f).mean(2) / distance[:, None]
    pressure_dx = (pressure[:, :, upper] - pressure[:, :, lower]) / distance[:, None]
    diamagnetic = pressure_dx * f.mean(1) / density
    v = avg(np.concatenate((electric[:, None], diamagnetic), axis=1)) * unit
    return v, z


def spatial(z, label, speed):
    now = z @ BASIS
    target = label @ BASIS
    mass = abs(now) * abs(target)
    angle = np.angle(target)
    values = []
    for dy in speed:
        a = np.pi / 6 * dy[..., None] * K
        factor = np.cos(a) - 1j * np.sin(a)
        factor[..., -1] = factor[..., -1].real
        moved = (z * factor) @ BASIS
        values.append((mass * (1 - np.cos(angle - np.angle(moved)))).sum((0, 2, 3)))
    return np.stack(values)


def compare(actual, expected):
    require(actual.shape == expected.shape, "Wrong verification dimensions")
    np.testing.assert_array_equal(actual == 0, expected == 0)
    valid = expected != 0
    return abs(actual[valid] / expected[valid] - 1)


def verify(x, ix, geo, params, score):
    gamma, beta, offsets = params
    v, z = direct(x, geo)
    diff = np.max(abs(v[ix[..., 0]] - score["profile"]))
    checks = []
    for g, j, w in ((0, 1, 0), (1, 1, 1), (0, 2, 2)):
        a, b = ix[g, :, 0], ix[g, :, j]
        e, s, q = np.moveaxis(v[a], 1, 0)
        rules = [np.zeros_like(e), e, 1.25 * e, gamma * e, e + s / 2, e + beta * q, e + offsets]
        rules += [e + coef * s for coef in r.ALPHAS if coef not in (0, 0.5)]
        computed = spatial(z[a], z[b], j * np.array(rules))
        checks.extend(compare(computed, score["loss"][w]))
    truth = [
        {
            "n24": (z[a] @ BASIS).swapaxes(1, 2),
            "density24_1": (z[b] @ BASIS).swapaxes(1, 2),
            "d": v[a],
        }
        for a, b, _ in ix[0]
    ]
    contrast = []
    for g, sl in enumerate(ph.REGIONS.values()):
        err, hist, support = pair.verify(truth, beta, sl)
        np.testing.assert_array_equal(score["support"][g], support)
        contrast.extend(compare(err, score["diff"][g]))
        contrast.extend(compare(hist, score["past"][g]))
    return float(diff), np.asarray(checks), np.asarray(contrast)


def run(root, panel, cache, folder, out):
    src.guard(root, folder, cache, panel.parent)
    index, clocks, ends, _ = src.panel_index(panel, cache)
    params = r.controls(folder)
    info = json.loads((folder / "scan/done.json").read_bytes())
    log = json.loads((folder / "source/complete.json").read_bytes())
    require(info["inputs"] == exports.digest(folder / "source/complete.json"), "Changed manifest")
    profiles, phase, paired = [], [], []
    for j, c in enumerate(e5_panel.training(), 1):
        src.guard(root, folder, cache, panel.parent, folder / "scan", folder / "source")
        require(
            exports.digest(folder / "source" / (c.sid + ".json")) == log["receipts"][c.sid],
            "Changed observations",
        )
        x, ix, _, geo = r.observations(folder, cache, index, clocks, ends, c)
        path = folder / "scan" / (c.sid + ".npz")
        require(exports.digest(path) == info["files"][path.name], "Changed score")
        with np.load(path) as a:
            h, s, q = verify(x, ix, geo, params, dict(a))
        profiles.append(h)
        phase.extend(s)
        paired.extend(q)
        if j % 20 == 0:
            print("verified", j, flush=True)
    require(max(profiles) < 1e-10 and max(phase) < 1e-9 and max(paired) < 1e-9, "Check failed")
    src.write_json(
        out,
        "verification.json",
        {
            "simulations": len(profiles),
            "profile_max_patch_error": float(max(profiles)),
            "spatial_sums": len(phase),
            "spatial_max_relative": float(max(phase)),
            "supported_modal_sums": len(paired),
            "modal_max_relative": float(max(paired)),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "panel", "cache", "folder", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
