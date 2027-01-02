"""Authenticate all attempts and compare only completed, matched observations."""

import json
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.drift import reduce as prior_tables
from gyrofluid.drift import run as prior_run
from gyrofluid.flux.score import RESOLVED, norm_error, rms
from gyrofluid.geometric import chart
from gyrofluid.inner import audit, dynamics
from gyrofluid.inner import reduce as shared
from gyrofluid.ladder.cases import verify
from gyrofluid.node import waves
from gyrofluid.slope import effects, ledger, panel, run, score
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import require

REV = "a60257c509a0bf01c7fd81a0572df9c5e9a15970"
PIN = "4de911df20e0d2f0480cf014feb40817346a9e5238c98f20fe9ef26f340e31ed"


def final(lane):
    inputs.guard(lane.path)
    require(
        not lane.receipt["exit"]
        and run.base.digest(lane.path / "handoff.f64") == run.base.digest(lane.path / "final.f64"),
        "endpoint mismatch",
    )
    return np.fromfile(lane.path / "final.f64", "<f8").reshape(audit.SHAPE)[0, ..., 0]


def phi(lane, stem):
    return np.fromfile(lane.path / (stem + ".f64"), "<f8").reshape(36, 16, 24, 8)


def comparisons(old, packet, g, clocks):
    results = {}
    for sub in score.STEPS:
        req = (*run.STARTS[0], "N", sub)
        folder = old / run.name(req)
        inputs.guard(folder)
        rec = json.loads((folder / "receipt.json").read_bytes())
        prev = prior_tables.lane(req, old, rec, packet, g, clocks, prior_run.clocks)
        require(
            prev.full[1] and prev.active[1] and not prev.inner["touched"], "flagged archived start"
        )
        results[sub] = score.field(final(prev))
    return results


def reduce(root, prior, inner, buffer, node, flux, drift, job, dest):
    inputs.guard(root, prior, inner, buffer, node, flux, drift, job, dest, Path(__file__).parent)
    old, live = panel.archive(root, prior, inner, buffer, node, flux, drift)
    folder, packet, receipts = audit.checked(job, REV, PIN, run.PANEL, live, members=run.outputs)
    sid, _, t0 = run.STARTS[0]
    g, snaps = cases.load(root, sid, 24)
    geometry = verify(root, sid)[3]
    geo = chart.nodal(g)[:2]
    refs = {f: (snaps[f][0], snaps[f][1][0, ..., 0]) for f in (t0, t0 + 1)}
    clocks = [r[0] for r in refs.values()]
    targets = [score.native(snaps[f][1]) for f in refs]
    k0, k1 = [t[1] for t in targets]
    archive = comparisons(old, packet, g, clocks)
    initial = np.frombuffer(
        packet[str(run.paths(run.STARTS[0])[0])], "<f8", offset=36 * 16 * 20 * 8
    ).reshape(2, 36, 16, 24, 8, 6)
    seed = score.field(initial[0, ..., 0])
    for a, b in zip(seed, targets[0], strict=True):
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1.0e-14)
    tables = {
        key: []
        for key in (
            "runs",
            "examples",
            "intervention",
            "parent",
            "modes",
            "density",
            "spectrum",
            "trace",
            "errors",
            "profiles",
            "stops",
            "radial_stages",
            "outer_stages",
            "waves",
            "scores",
            "terms",
            "balance",
            "history",
            "components",
            "processes",
            "response",
            "stencil",
        )
    }
    reference = {}
    for frame in refs:
        n, p = snaps[frame][1][[0, 8], :2].swapaxes(2, 3) @ cases._basis()
        reference[frame], row = effects.action(geo, n, p)
        tables["stencil"].append(
            {"scheme": "kinetic", "sub": 0, "frame": frame, "common_rel": 0.0} | row
        )
    states = {}
    ledgers = {}
    for req in run.PANEL:
        inputs.guard(dest, folder / run.name(req))
        key = req[3:]
        arm, sub = key
        lane = prior_tables.lane(req, folder, receipts[req], packet, g, clocks, run.clocks)
        tag = dynamics.label(req)
        shared.account(lane, tables)
        shared.snapshots(lane, snaps, {}, geometry, tables)
        frame_rows, vectors = waves.evaluate(lane, refs)
        tables["waves"].extend(frame_rows.values())
        bins, stats = ledger.load(
            lane.path, arm, sub, lane.it, lane.stop["stage"] if lane.stop else 0
        )
        origin = phi(lane, "origin")
        direct, symbol = ledger.initial(g, initial, origin)
        err = abs(bins[0, ..., :58] - direct).max()
        require(err < 1.0e-10, "origin slope mismatch")
        tables["balance"].append(tag | stats | {"initial_error": err, "symbol_error": symbol})
        np.testing.assert_allclose(seed[0], vectors[4], atol=1e-14, rtol=0)
        for frame in frame_rows:
            if frame == t0:
                n = initial[0, ..., 0]
                pot = origin
            else:
                n = final(lane)
                pot = phi(lane, "potential")
            value, metrics = effects.action(geo, n[:2], pot[:2])
            err = norm_error(value, reference[frame])
            tables["stencil"].append(
                {"scheme": arm, "sub": sub, "frame": frame, "common_rel": err} | metrics
            )
        if lane.receipt["exit"]:
            continue
        end = score.field(n)
        np.testing.assert_allclose(end[0], vectors[5], atol=1e-14, rtol=0)
        states[key] = end
        ledgers[key] = bins
        row = (
            tag
            | {
                "full": int(lane.full[1]),
                "active": int(lane.active[1]),
                "touched": lane.inner["touched"],
                "common_rate_rel": err,
            }
            | score.comparison(seed, end, targets, archive[sub])
            | effects.close(bins, seed, end)
        )
        row["added_rel"] = rms(effects.pieces(bins[1:].sum(0))[..., 58]) / rms(k1)
        tables["scores"].append(row)
        tables["components"].extend(score.details(tag, end[1], k1))
        if score.eligible(row):
            tables["terms"].extend(effects.term_rows(tag, bins, seed[1], end[1], (k0, k1)))
            tables["processes"].extend(effects.combine(tag, bins, end[1], k1))
            tables["history"].extend(effects.history(tag, bins, seed, end, clocks))
    tables["decisions"] = list(score.decisions(tables["scores"], states, k1))
    for row in tables["scores"]:
        if row["paired"]:
            arm = row["scheme"]
            sub = row["sub"]
            key = (arm, sub)
            control = ("N", sub)
            delta = effects.change(
                states[control][1], states[key][1], k1, ledgers[key], ledgers[control], arm
            )
            np.testing.assert_allclose(
                [delta["net_move"], delta["direct_move"]],
                [row["slope_move_vs_N"], row["added_rel"]],
                atol=1.0e-12,
            )
            tables["response"].append({"scheme": arm, "sub": sub} | delta)
    n = sum(r["saved"] for r in tables["runs"])
    ok = sum(r["eligible"] for r in tables["scores"])
    expected = {
        "runs": 18,
        "balance": 18,
        "waves": n,
        "trace": n,
        "errors": 6 * n,
        "spectrum": 12 * n,
        "scores": n - 18,
        "terms": 60 * ok,
        "components": 16 * (n - 18),
        "history": 11 * ok,
        "processes": 12 * ok,
        "stencil": n + 2,
        "decisions": 9,
        "response": sum(r["paired"] for r in tables["scores"]),
    }
    require(all(len(tables[k]) == m for k, m in expected.items()), "incomplete panel")
    for row in tables["spectrum"]:
        if min(row["amp"], row["ref"]) <= RESOLVED:
            row.update(signed=None, coherence=None, angle_deg=None)
    for key in ("density", "radial_stages", "outer_stages", "modes"):
        del tables[key]
    response.output(dest, {key: rows for key, rows in tables.items() if rows})


if __name__ == "__main__":
    import sys

    reduce(*map(Path, sys.argv[1:]))
