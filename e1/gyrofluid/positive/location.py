"""Where does a fixed-mode response occur? Keep raw failures separate from endpoints."""

import csv

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.geometric import chart
from gyrofluid.limiter import compare, run
from gyrofluid.spatial import cases, score

REGIONS = {"onset": slice(2), "dg": slice(2, 11), "hybrid": slice(11, None)}


def project(a, b):
    # Signed least-squares coefficient of b in a, whole complex vector.
    return score.ratio(np.vdot(b, a).real, np.vdot(b, b).real)


def partition(start, ref, pred):
    require = score.require
    require(start.shape == ref.shape == pred.shape == (36, 16), "radial support")
    rows = []
    for region, r in REGIONS.items():
        a, b, c = start[r], ref[r], pred[r]
        row = {"region": region}
        for label, y in [("start", start), ("ref", ref), ("model", pred)]:
            row[label + "_share"] = score.ratio(np.vdot(y[r], y[r]).real, np.vdot(y, y).real)
            row[label + "_rms"] = score.norm(y[r])
        row.update(
            ref_gain=score.ratio(score.norm(b), score.norm(a)),
            gain=score.ratio(score.norm(c), score.norm(a)),
            projection=project(c, b),
            persistence=project(a, b),
            persistence_error=score.ratio(score.norm(a - b), score.norm(b)),
            **score.modal(c, b),
        )
        rows.append(row)
    for label in ("start", "ref", "model"):
        if rows[0][label + "_share"] is not None:
            np.testing.assert_allclose(sum(r[label + "_share"] for r in rows), 1.0, atol=2.0e-14)
    return rows


def reserve(state):
    n, m, e, _p = state
    if not np.isfinite(state).all() or n <= 0:
        return None
    return e - m * m / (2 * n)


def failures(state, j, stop):
    # state[species,x,z,y,b,quantity], j[x,z,b], unweighted Gauss values
    x, z, y, i = [int(stop[k]) for k in ("x", "z", "y", "node")]
    s = int(stop["species"] == "ion")
    first = state[s, x, z, y]
    v = j[x, z] @ first[:, :4] / j[x, z].sum()
    energy = reserve(v)
    n, m, h, p = state[..., :4].transpose(5, 0, 1, 2, 3, 4)
    finite = np.isfinite(state).all(axis=-1)
    density = n <= 0
    nodal = density | ~finite | (p <= 0) | (2 * n * (h - p) <= m * m)

    def mean(a):
        return (a * j[:, :, None, :]).sum(-1) / j.sum(-1)[:, :, None]

    N, M, H, P = map(mean, (n, m, h, p))
    mass_loss = N <= 0
    bad = mass_loss | ~finite.all(-1) | (P <= 0) | (2 * N * (H - P) <= M * M)
    selected = {
        "n_min": float(first[:, 0].min()),
        "n_bar": v[0],
        "P_bar": v[3],
        "thermal_bar": energy,
        "parallel_bar": None if energy is None else energy - v[3],
        "total_possible": int(energy is not None and energy > 0),
        "fixed_P_possible": int(energy is not None and 0 < v[3] < energy),
        "n_unchanged_possible": int(np.all(first[:, 0] > 0) and energy is not None and energy > 0),
    }
    rows = []
    for species, name in enumerate(("elc", "ion")):
        rows.append(
            dict(
                species=name,
                reported=int(s == species),
                x=x,
                y=y,
                z=z,
                node=i,
                bad_gauss=int(nodal[species].sum()),
                bad_cells=int(nodal[species].any(-1).sum()),
                bad_means=int(bad[species].sum()),
                nonpositive_n=int(density[species].sum()),
                nonpositive_N=int(mass_loss[species].sum()),
                n_loss_cells_positive_N=int((density[species].any(-1) & (N[species] > 0)).sum()),
                no_thermal_reserve=int(
                    ((N[species] > 0) & (2 * N[species] * H[species] <= M[species] ** 2)).sum()
                ),
                **(selected if s == species else dict.fromkeys(selected)),
            )
        )
    return rows


def comparison(older, current, actions):
    previous = compare.keyed(older / "runs.csv")
    now = compare.keyed(current / "runs.csv")

    def table(path):
        with (path / "modes.csv").open() as f:
            data = list(csv.DictReader(f))

        def key(r):
            return (*[r[x] for x in compare.LABELS], int(float(r["step"])), int(float(r["k"])))

        result = {key(r): float(r["ne"]) for r in data}
        score.require(len(result) == len(data), "duplicate amplitudes")
        return result

    old, new = map(table, (older, current))
    result = []
    for k, a in actions.items():
        sid, ny, tag, _arm, _d, steps = k
        n = now[k]
        p = previous[k]
        contact = int(a["change_step"]) if a["change_step"] else None
        before = compare.accepted(p)
        scale = float(n["duration_us"]) / int(steps)
        for mode in score.targets(sid, int(ny), int(tag)):
            clocks = [
                v[-2]
                for v in old
                if v[:6] == k
                and v[-1] == mode
                and v in new
                and (contact is None or v[-2] <= contact)
            ]
            last = max(clocks)
            value = (*k, last, mode)
            ref, measured = old[value], new[value]
            result.append(
                dict(zip(compare.LABELS, k, strict=True))
                | {
                    "k": mode,
                    "contact_step": contact,
                    "contact_kind": a["change_kind"],
                    "contact_us": None if contact is None else scale * contact,
                    "previous_last_us": before,
                    "last_common_step": last,
                    "previous_ne": ref,
                    "new_ne": measured,
                    "abs_difference": abs(measured - ref),
                    "relative_difference": score.ratio(abs(measured - ref), ref),
                }
            )
    return result


def spectrum(a):
    """Equal-cell spectrum; first remove the local constant exactly."""
    y = a.shape[1]
    score.require(y in (24, 48), "native sector")
    v = a - a[:, :1]
    v -= v.mean(axis=1, keepdims=True)
    energy = np.abs(np.fft.rfft(v, axis=1, norm="forward")[:, 1:]) ** 2
    power = 2 * energy.mean(axis=(0, 2))
    power[-1] *= 0.5
    total = power.sum()
    np.testing.assert_allclose(total, np.mean(v**2), rtol=2.0e-12, atol=1.0e-32)
    return (
        v,
        power,
        {
            "rms": np.sqrt(total),
            "peak": int(np.argmax(power)) + 1 if total else None,
            "peak_share": score.ratio(power.max(), total),
            "inner_share": score.ratio(np.sum(v[:2] ** 2), np.sum(v**2)),
        },
    )


def sector(start, reference, estimate):
    states = [spectrum(a) for a in (start, reference, estimate)]
    summary = {}
    bins = [{"k": i + 1} for i in range(len(states[0][1]))]
    ref, truth, _ = states[1]
    for label, (v, p, metrics) in zip(("start", "ref", "model"), states, strict=True):
        if label != "ref":
            metrics["overlap"] = (
                float(np.minimum(p / p.sum(), truth / truth.sum()).sum())
                if p.sum() and truth.sum()
                else None
            )
            metrics.update(score.modal(v, ref))
        summary.update({label + "_" + k: a for k, a in metrics.items()})
        for row, x in zip(bins, p, strict=True):
            row[label + "_rms"] = np.sqrt(x)
            row[label + "_share"] = score.ratio(x, p.sum())
    return summary, bins


def measure(root, folder, older, current, out):
    inputs.guard(root, folder, older, current, out)
    trials = compare.keyed(current / "runs.csv")
    acts = compare.keyed(current / "activity.csv")
    gains = compare.keyed(current / "gains.csv", ("k",))
    stops = compare.keyed(current / "stops.csv") if (current / "stops.csv").is_file() else {}
    endpoint = []
    lost = []
    sectors = []
    bins = []
    for sid, ny in run.GRIDS:
        g, snaps = cases.load(root, sid, ny)
        j = chart.nodal(g)[..., 0]
        for k, r in trials.items():
            if k[:2] != (sid, str(ny)) or r["status"] == "rejected":
                continue
            base = dict(zip(compare.LABELS, k, strict=True))
            tag, width = int(k[2]), int(k[4])
            target = folder / run.name(k)
            inputs.guard(target)
            if r["status"] == "complete" and not tag:
                continue
            path = target / ("final.f64" if r["status"] == "complete" else "failure.f64")
            raw = np.fromfile(path, "<f8").reshape((2, 36, 16, ny, 8, width))
            if r["status"] == "stop":
                lost.extend(base | v for v in failures(raw, j, stops[k]))
                continue
            field = raw[0, ..., 0].mean(-1).swapaxes(1, 2)
            diagnostics, spectra = sector(
                snaps[tag][1][0, ..., 0], snaps[tag + 1][1][0, ..., 0], field
            )
            eligibility = {"screen_pass": r["screen_pass"], "active_pass": r["active_pass"]}
            sectors.append(base | eligibility | diagnostics)
            bins.extend(base | eligibility | data for data in spectra)
            for mode in score.targets(sid, ny, tag):
                start, truth = [score.mode(snaps[f][1][0, ..., 0], mode) for f in (tag, tag + 1)]
                pred = score.mode(field, mode)
                metrics = gains[(*k, str(mode))]
                np.testing.assert_allclose(
                    score.norm(pred) / score.norm(start),
                    float(metrics["gain"]),
                    atol=1.0e-10,
                    rtol=1.0e-8,
                )
                for data in partition(start, truth, pred):
                    endpoint.append(
                        base
                        | {
                            "k": mode,
                            "screen_pass": r["screen_pass"],
                            "active_pass": r["active_pass"],
                        }
                        | data
                    )
    score.require(
        len(lost) == 2 * len(stops)
        and len(endpoint) == 3 * sum(bool(a["gain"]) for a in gains.values()),
        "coverage",
    )
    rows = {
        "contact": comparison(older, current, acts),
        "regions": endpoint,
        "deficits": lost,
        "sectors": sectors,
        "spectrum": bins,
    }
    response.output(out, {k: v for k, v in rows.items() if v})
