"""E10-SEP: test the even/odd winding prediction without measuring either end cell."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from forecast.exports import digest

from e9.score import write

from . import channels as prior
from . import replica_inputs as cached
from .replica import axisymmetric, windows
from .sep import WINDOWS, guard
from .sep_report import expected, load, selections
from .sep_trace import q
from .surface import drift, geometry
from .surface_check import SHELLS

MIDDLE = (3, 4, 5)
OBSERVABLES = ("phi", "ni", "rate")
SECTIONS = {"closed": (1, 11), "open": (12, 22)}


def fraction(a):
    """Power of the constant-in-z projection divided by the total, summed across t."""
    power = (abs(a) ** 2).sum((0, -2))
    if np.any(power <= 0):
        raise ValueError("Missing mode power")
    ratio = (abs(a.sum(-2)) ** 2).sum(0) / (a.shape[-2] * power)
    if not np.all((ratio >= 0) & (ratio <= 1 + 1e-12)):
        raise ValueError("Bad coherence fraction")
    return ratio


def measure(c, values, geo, reference):
    g = geometry(axisymmetric(geo)[0], SHELLS)
    n, phi = values[:, :, 1:-1].astype(float).transpose(1, 0, 2, 4, 3)
    v = drift(phi, g)[0]

    def harmonics(a):
        return np.fft.rfft(a[..., 2:14, :], norm="forward")[..., 3:6]

    density, potential, speed = map(harmonics, (n / 1e20, phi, v))
    product = 2 * (density.conj() * speed).real * g["measure"][:, 2:14, None]
    result = []
    for i, sl in enumerate((slice(None), slice(100), slice(100, 200))):
        observed = product[sl].mean(0)
        np.testing.assert_allclose(
            observed, reference[i, :, 2:14, 2:5], rtol=1e-11, atol=1e-11, err_msg=c.sid
        )
        result.append(np.stack([fraction(potential[sl]), fraction(density[sl]), observed.sum(-2)]))
    return np.stack(result)


def nodes(k, region):
    x = np.arange(region[0], region[1] + 1)
    phase = 3 * k * q((x + 0.5) / 300)
    m = np.arange(int(np.ceil(phase.min())), int(np.floor(phase.max())) + 1)
    nearest = x[abs(m[:, None] - phase).argmin(1)]
    if len(m) < 3 or np.any(np.diff(nearest) <= 0):
        raise ValueError("No distinct bracketing surfaces")
    return m, nearest


def contrasts(values, k, region, *, skip_inner=False):
    m, x = nodes(k, region)
    if skip_inner:
        m, x = m[x != 1], x[x != 1]
    y = values[..., x - 1]
    w = np.diff(x)[:-1] / (x[2:] - x[:-2])
    line = y[..., :-2] * (1 - w) + y[..., 2:] * w
    return (y[..., 1:-1] - line) * (-1.0) ** m[1:-1]


def diagnostic(values, region, *, skip_inner=False):
    terms = []
    for j, k in enumerate(MIDDLE):
        part = contrasts(values[..., j], k, region, skip_inner=skip_inner)
        terms.append(part.mean(-1))
    return np.stack([*terms, np.mean(terms, axis=0)], axis=-1)


def support():
    for name, region in SECTIONS.items():
        for k in MIDDLE:
            m, x = nodes(k, region)
            phase = 3 * k * q((x + 0.5) / 300)
            for i, (n, col, actual) in enumerate(zip(m, x, phase, strict=True)):
                yield {
                    "region": name,
                    "k": k,
                    "m": n,
                    "x": col,
                    "winding": actual,
                    "center": int(0 < i < len(m) - 1),
                }


def aggregate(c, o):
    pos, stronger = c > 0, c > o
    return {
        "pairs": len(c),
        "closed": c.mean(),
        "open": o.mean(),
        "difference": (c - o).mean(),
        "closed_positive": int(pos.sum()),
        "stronger_closed": int(stronger.sum()),
        "both": int((pos & stronger).sum()),
        "passes": int(
            c.mean() > 0
            and c.mean() > o.mean()
            and pos.mean() > 0.5
            and stronger.mean() > 0.5
            and (pos & stronger).mean() > 0.5
        ),
    }


def arms(a):
    return {"nt": a[:, 0], "pt": a[:, 1], "average": a.mean(1), "delta": a[:, 0] - a[:, 1]}


def report(data, ids, controls, dest):
    # pair, NT/PT, window, field, x, k
    if data.shape != (116, 2, 3, 3, 34, 3) or not np.isfinite(data).all():
        raise ValueError("Wrong support")
    closed = diagnostic(data, SECTIONS["closed"])
    inner = diagnostic(data, SECTIONS["closed"], skip_inner=True)
    opened = diagnostic(data, SECTIONS["open"])
    scores, profiles, pairs = [], [], []
    for group, mask in selections(ids, controls).items():
        for w, time_key in enumerate(WINDOWS[:3]):
            for j, field in enumerate(OBSERVABLES):
                tag = {"group": group, "window": time_key, "field": field}
                o = arms(opened[mask, :, w, j])
                for test, values in (("primary", closed), ("without_x1", inner)):
                    for label, c in arms(values[mask, :, w, j]).items():
                        for ix, k in enumerate((*MIDDLE, "mean")):
                            scores.append(
                                {
                                    **tag,
                                    "test": test,
                                    "arm": label,
                                    "k": k,
                                    **aggregate(c[:, ix], o[label][:, ix]),
                                }
                            )
                if w == 0:
                    for label, xk in arms(data[mask, :, w, j]).items():
                        for x, row in zip(SHELLS, xk.mean(0), strict=True):
                            profiles.append(
                                {
                                    **tag,
                                    "arm": label,
                                    "x": x,
                                    **dict(zip(("k3", "k4", "k5"), row, strict=True)),
                                }
                            )
    for i, sid in enumerate(ids):
        for w, time_key in enumerate(WINDOWS[:3]):
            for j, field in enumerate(OBSERVABLES):
                row = {"nt": sid, "pt": controls[sid][0], "window": time_key, "field": field}
                for location, a in (("closed", closed), ("open", opened), ("without_x1", inner)):
                    for side, arm in enumerate(("nt", "pt")):
                        for b, k in enumerate(MIDDLE):
                            row[f"{location}_{arm}_{k}"] = a[i, side, w, j, b]
                pairs.append(row)
    for key, rows in (
        ("parity", scores),
        ("parity-radii", profiles),
        ("parity-pairs", pairs),
        ("nodes", list(support())),
    ):
        write(dest / (key + ".csv"), rows)


def main(panel, src, cuts, dest):
    os.umask(0o077)
    guard(panel, src, dest)
    guard(panel, cuts, dest)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    controls = expected()
    ids = sorted(controls)
    proof = json.loads((src / "complete.json").read_bytes())
    if digest(src / "complete.json") != json.loads((cuts / "complete.json").read_bytes())["source"]:
        raise ValueError("Changed source receipts")
    ref = load(cuts, ids, controls)["modes"]
    index, clocks, ends, spans, starts = cached.cohort(panel)
    data = []
    for i, (a, b) in enumerate(sorted(prior.pairs(), key=lambda ab: ab[0].sid)):
        lo, hi = windows(a, b, clocks, ends, spans)["common"][0]
        if a.sid != ids[i] or b.sid != controls[a.sid][0]:
            raise ValueError("Panel mismatch")
        for j, c in enumerate((a, b)):
            guard(panel, src, dest)
            start = starts[c]
            if digest(src / "receipts" / (c.sid + ".json")) != proof["receipts"][c.sid]:
                raise ValueError("Changed cut evidence")
            f, g = cached.restore(
                src, c, index[c.sid], cached.marker(index, c), start, len(clocks[c][0])
            )
            values = np.load(f, mmap_mode="r", allow_pickle=False)
            with np.load(g, allow_pickle=False) as rec:
                geo = {k: rec[k] for k in ("x", "y", "z", "jacobgeo", "bmag", "b_i")}
            data.append(measure(c, values[lo - start : hi - start], geo, ref[i, j]))
        print(time.strftime("%F %T %Z"), f"{i + 1}/116", "verified", flush=True)
    guard(panel, src, dest)
    report(np.stack(data).reshape(116, 2, 3, 3, 34, 3), ids, controls, dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "src", "cuts", "dest"):
        cli.add_argument(name, type=Path)
    main(**vars(cli.parse_args()))
