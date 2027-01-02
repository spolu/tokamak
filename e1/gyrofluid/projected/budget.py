"""How common x and opposite xy evolve. No intermediate kinetic data."""

import numpy as np

from gyrofluid import start
from gyrofluid.flux import pair
from gyrofluid.flux.score import norm_error, rms
from gyrofluid.node import waves
from gyrofluid.projected import shape
from gyrofluid.projected.reference import MODES
from gyrofluid.slope import ledger, resolve
from gyrofluid.slope.effects import projection
from gyrofluid.spatial.score import ratio, require

TARGETS = {"x_common": (0, 1), "xy_opposite": (1, 4)}
CHANNELS = ("common", "opposite")
GROUPS = resolve.GROUPS | {
    "drive_z": (32, 40),
    "mean_x": (1, 9, 17),
    "mean_z": (33, 41),
    "nonlinear": (2, 10, 18, 26, 34, 42, 50),
    "magnetic": (4, 12, 20, 28, 36, 44, 52),
    "loss_source": (56, 57),
}


def values(h, kinetic, final, error):
    r = {"size": ratio(rms(h), rms(kinetic))}
    for key, t in [("increment", kinetic), ("final", final), ("baseline_error", error)]:
        p = projection(t, h) if t is not None else None
        r[key + "_re"] = p.real if p is not None else None
        r[key + "_im"] = p.imag if p is not None else None
    return r


def trace(tag, seed, times, bins):
    path = seed[:2].copy()
    for i, chunk in enumerate(bins):
        if i:
            path += chunk[..., 59]
        v = pair.split(path)
        row = tag | {"bin": i, "time_us": 1e6 * (times[0] + i * (times[1] - times[0]) / 10)}
        for k, r in resolve.radial({}, path, path):
            if k == "radial":
                row[r["parity"] + "_facing"] = r["facing_fraction"]
        for key, (a, b) in TARGETS.items():
            u = v[a, :, b]
            row[key + "_rms"] = rms(u)
            row[key + "_gain"] = waves.gain(rms(u), rms(pair.split(seed[:2])[a, :, b]))
        for key, a, b in [
            ("even", v[1, :, 0], v[0, :, 1]),
            ("odd", v[0, :, 2], v[1, :, 4]),
            ("joint", v[0, :, 1], v[1, :, 4]),
        ]:
            row[key + "_cos"], _, row[key + "_deg"] = waves.alignment(a, b)
        yield row


def integrated(tag, poly, matrix, kinetic, final, base, tables):
    """For P minus N keep the same kinetic and baseline-error directions."""
    term = pair.split(poly[1:].sum(0))
    instant = pair.split(poly[0])
    coupling = matrix[1:].sum(0)
    observed = pair.split((kinetic[1] - kinetic[0])[:2])
    now = pair.split(final[:2])
    error = pair.split((base - kinetic[1])[:2]) if base is not None else None
    slots = [n for group in GROUPS.values() for n in group]
    require(len(slots) == len(set(slots)), "overlapping budget")
    require(
        not np.take(term, sorted(set(range(59)) - set(slots)), axis=-1).any(),
        "unclassified process",
    )
    for key, (i, j) in TARGETS.items():
        ref = observed[i, :, j]
        model = now[i, :, j]
        bias = error[i, :, j] if error is not None else None

        def record(v, ref=ref, model=model, bias=bias):
            return values(v, ref, model, bias)

        header = tag | {"mode": key}
        v = term[i, :, j]
        for k, (place, kind) in enumerate(ledger.LABELS):
            tables["terms"].append(
                header | {"term": k, "region": place, "component": kind} | record(v[:, k])
            )
        for group, indices in (GROUPS | {"total": (59,)}).items():
            h = v[:, indices].sum(-1)
            origin = instant[i, :, j][:, indices].sum(-1)
            tables["processes"].append(
                header
                | {"process": group, "origin_rms_us": rms(origin) * start.CS * 1e-6}
                | record(h)
            )
        signal = coupling[:, i, j]
        np.testing.assert_allclose(
            signal.sum((1, 2)), v[:, 25] + v[:, 49], atol=2.0e-11, rtol=1.0e-10
        )
        for a, name in enumerate(CHANNELS):
            for b, mode in enumerate(MODES):
                h = signal[:, a, b]
                tables["coupling"].append(header | {"input": mode + "_" + name} | record(h))
        source = signal[:, 1 - i, 4 if i == 0 else 1]
        total = v[:, 25] + v[:, 49]
        tables["links"].append(
            header
            | {
                "cross_size": ratio(rms(source), rms(ref)),
                "rest_size": ratio(rms(total - source), rms(ref)),
                "cross_cos": waves.alignment(source, total)[0],
                "cross_fraction": projection(total, source).real if rms(total) else None,
                "residual": norm_error(source, total),
            }
            | record(total)
        )


def measure(states, ledgers, clocks, eligible, paired, seed, kinetic, tables):
    for (arm, sub), end in states.items():
        if not eligible[arm, sub]:
            continue
        tag = {"scheme": arm, "sub": sub}
        poly, mat = ledgers[arm, sub]
        tables["history"].extend(trace(tag, seed, clocks, poly))
        shape.allocate(tag, seed, poly, GROUPS, tables)
        base = states["N", sub] if paired else None
        integrated(tag, poly, mat, kinetic, end, base, tables)
        if paired and arm == "P":
            previous, old = ledgers["N", sub]
            integrated(
                tag | {"scheme": "P-N"}, poly - previous, mat - old, kinetic, end, base, tables
            )
            for key, (i, j) in TARGETS.items():
                change = pair.split((end - base)[:2])[i, :, j]
                budget = pair.split((poly - previous)[1:, ..., 59].sum(0))[i, :, j]
                tables["changes"].append(
                    tag
                    | {
                        "mode": key,
                        "gap": ratio(
                            rms(budget - change), rms(pair.split(kinetic[1][:2])[i, :, j])
                        ),
                        "move": ratio(rms(change), rms(pair.split(kinetic[1][:2])[i, :, j])),
                        "movement_cos": waves.alignment(
                            change, pair.split((kinetic[1] - base)[:2])[i, :, j]
                        )[0],
                    }
                )
