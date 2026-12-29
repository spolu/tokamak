"""One-step transfer of moment equations; keep only small cross products per run."""

import argparse
import time
from pathlib import Path

import numpy as np

from . import inputs
from .balance import DT, Chart, avg, fluct, species

REGIONS = {"closed": slice(2, 12), "open": slice(12, 34)}


def phase(displacement, length):
    return np.exp(-2j * np.pi * displacement * np.arange(13)[:, None] / length)


def shift(f, factor):
    return np.fft.irfft(np.fft.rfft(f, axis=2) * factor, n=24, axis=2)


def moving(state, terms, chart, speed, factor, extra):
    """Predict t+1 from t and t−1. No t+1 input, including in the frame change."""
    previous, now, future = state[:-2], state[1:-1], state[2:]
    derivative = speed * chart.diff(state, 1)
    net = terms["E"] + terms["S"] + terms["C"] + terms["G"]
    residual = (net + derivative) * DT
    now_phase, past_phase = factor[1:-1], factor[:-2]
    lag = now - shift(previous, past_phase)
    old = shift(residual[:-2], past_phase)
    out = {
        "target": future - now,
        "prior": now - previous,
        "euler": DT * net[1:-1],
        "rotate": shift(now, now_phase) - now,
        "R": shift(residual[1:-1], now_phase),
        "lag": shift(lag, now_phase),
        "old": shift(old, now_phase),
        "E": shift(DT * (terms["E"][1:-1] + derivative[1:-1]), now_phase),
        "S": shift(DT * terms["S"][1:-1], now_phase),
    }
    # Add a deliberately misregistered history control without changing the present.
    out["wrong"] = np.roll(out["lag"], 12, 2)
    out["wrong_old"] = np.roll(out["old"], 12, 2)
    for key in extra:
        out[key] = shift(DT * terms[key][1:-1], now_phase)
    return out


def center(state, terms):
    """Balance only; the centered time derivative is never a forecast feature."""
    scale = DT
    return {
        "target": (state[2:] - state[:-2]) * 0.5,
        **{k: scale * a[1:-1] for k, a in terms.items()},
    }


def grams(features, jac, mode):
    """Separate y-fluctuation and J-weighted radial-profile scores, same stencil support."""
    for area, xs in REGIONS.items():
        zone = (slice(None), xs, slice(None), slice(2, -2))
        j = jac[zone[1:]]
        weight = j / j.sum(axis=(1, 2), keepdims=True)
        parts, radial = [], []
        for f in features.values():
            a = f[zone]
            parts.append(fluct(a).ravel())
            radial.append((weight * a).sum(axis=(2, 3)).ravel())
        for view, rows in (("fluct", parts), ("profile", radial)):
            if mode == "heat" and view == "profile":
                continue
            x = np.stack(rows)
            g = x @ x.T
            if not np.isfinite(g).all() or g[0, 0] <= 0:
                raise ValueError("Bad support")
            yield area, view, g


def designs(fields, chart, s, electric, speed, factor, measured):
    density = None
    for variable, state, terms in species(fields, chart, s, electric, measured):
        if variable == "heat":
            yield "heat", variable, {"target": state, **terms}
            continue
        yield "center", variable, center(state, terms)
        features = moving(state, terms, chart, speed, factor, terms.keys() - {"E", "S", "C", "G"})
        yield "step", variable, features
        if variable == "n":
            density = features
            continue
        # A diagnostic contrast: perpendicular changes not proportional to density.
        # Same coefficient for target AND every feature, frozen at the forecast origin.
        theta = avg(state[1:-1]) / avg(fields[1:-1, s])
        yield (
            "step",
            "thermal",
            {k: v - theta * density[k] if k in density else v for k, v in features.items()},
        )


def evaluate(fields, geo, t, order):
    if len(fields) != 100 or fields.shape[1] not in (9, 13):
        raise ValueError("Expected a complete tail")
    np.testing.assert_allclose(np.diff(t), DT, atol=1e-7, rtol=0)
    f = fields[:, :9].astype(float)
    measured = fields[:, 9:].astype(float) if fields.shape[1] == 13 else None
    chart = Chart(geo, order)
    electric = chart.electric(f[:, 8])
    speed = avg(electric[0][1])
    factor = phase(speed * DT, chart.step[1] * 24)
    record = {}
    for s, tag in enumerate(("e", "i")):
        for mode, variable, features in designs(f, chart, s, electric, speed, factor, measured):
            keys = ["target", *sorted(features.keys() - {"target"})]
            ordered = {k: features[k] for k in keys}
            for area, view, gram in grams(ordered, chart.j, mode):
                label = f"{mode}/{tag}/{variable}/{area}/{view}"
                record[label] = gram
                record["names/" + label] = np.array(keys)
    return record


def run(root, dest, cohort, orders):
    inputs.guard(root, dest)
    dest.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    pilot = cohort == "pilot"
    cases = inputs.pilot(root) if pilot else inputs.validation(root)
    for case, geo, fields, t, *model in cases:
        for src, x in zip((cohort,) if pilot else (cohort, "deep"), (fields, *model), strict=True):
            for order in orders:
                inputs.guard(dest, root, root / inputs.ARCHIVE)
                summary = evaluate(x, geo, t, order)
                with (dest / f"{src}-{order}-{case.sid}.npz").open("xb") as output:
                    np.savez(output, **summary)
                print(f"{time.monotonic() - start:.1f}s {src} {order} {case.sid}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("cohort", choices=("pilot", "validation"))
    parser.add_argument("--orders", type=int, nargs="+", default=[4, 2])
    args = parser.parse_args()
    run(args.root, args.dest, args.cohort, args.orders)
