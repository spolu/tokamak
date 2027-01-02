"""Bind every saved frame, exposure and rejection to the frozen inputs and worker receipts."""

import hashlib
import json
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.atlas import audit as previous
from gyrofluid.geometric import chart, reference
from gyrofluid.inner import ledgers, panel, run, static
from gyrofluid.positive.oracle import positive
from gyrofluid.spatial import cases, score
from gyrofluid.spatial.score import require

REV = "f75b77349a42cbd641b6e6c9898a967f3f39162b"
PIN = "2550a227025cb9ae76e5f127fa6b28d56269fea2f6932ac136bcbba5057ae8a0"
SHAPE = (2, 36, 16, 24, 8, 4)


def archive(root, prior, job):
    inputs.guard(root, prior, job, Path(__file__).parent)
    return checked(job, REV, PIN, run.PANEL, panel.prepare(root, prior))


def checked(job, revision, pin, requests, live, *, members=run.outputs, layout=None):
    """Common worker contract; each experiment supplies its own immutable pins and inputs."""
    inputs.guard(job, Path(__file__).parent)
    plan, proof, folder = response.checked(job, {revision})
    files = plan["files"]
    packet = {p: hashlib.sha256(v).hexdigest() for p, v in live.items()}
    require(
        {k: v for k, v in files.items() if k.startswith(("geometry/", "input/"))} == packet,
        "not the original packets",
    )
    program = "".join(files[k] for k in sorted(files) if k not in packet)
    require(hashlib.sha256(program.encode()).hexdigest() == pin, "unexpected implementation")
    with tarfile.open(job / "bundle.tgz", "r:gz") as f:
        table = {t.name: hashlib.file_digest(f.extractfile(t), "sha256").hexdigest() for t in f}
        require(table == files and len(table) == len(f.getmembers()), "input archive mismatch")
    log = (folder.parent / "worker.log").read_text().splitlines()
    require(re.fullmatch(r"preflight [0-9a-f]{64}", log[0]) is not None, "missing binary")
    require(
        {p.name for p in folder.iterdir()} == {run.name(j) for j in requests}, "roster mismatch"
    )
    receipts = {}
    for req in requests:
        path = folder / run.name(req)
        inputs.guard(path)
        r = json.loads((path / "receipt.json").read_bytes())
        n = len((path / "trace.csv").read_bytes().splitlines()) - 1
        require(
            r["request"] == list(req)
            and r["exit"] in (0, 3, 4)
            and r["binary"] == log[0].split()[1]
            and r["inputs"] == [files[str(f)] for f in run.paths(req)]
            and 0 < r["budget_s"] <= run.LIMIT
            and 0 < r["elapsed_s"] < r["budget_s"] + 100,
            "receipt mismatch",
        )
        require(
            set(r["outputs"]) == (layout(req) if layout else members)(r["exit"], n)
            and {f.name for f in path.iterdir()} == set(r["outputs"]) | {"receipt.json"},
            "file roster",
        )
        require(all(run.digest(path / k) == h for k, h in r["outputs"].items()), "output digest")
        receipts[req] = r
    # Thread progress lines can interleave; only trust the header and joined exit list.
    codes = [r["exit"] for r in receipts.values()]
    require(
        log[-1] == "terminal " + " ".join(map(str, codes))
        and proof["exit"] == int(any(codes)) == int((folder.parent / "status").read_text()),
        "panel exit",
    )
    return folder, live, receipts


def seconds(times, step, sub):
    require(isinstance(step, int) and 0 <= step <= (len(times) - 1) * sub, "accepted steps")
    a, b = divmod(step, sub)
    return times[a] + (times[a + 1] - times[a]) * b / sub if b else times[a]


def stop_record(path, log, req, it, jac):
    (line,) = [s for s in log.splitlines() if s.startswith("STOP ")]
    _, j, stage, reason, s, node, *values = line.split()
    stage, s, node = map(int, (stage, s, node))
    require(
        int(j) == it and stage in (1, 2, 3) and log.splitlines().count("PROPOSING 1") == 1,
        "not a raw candidate stop; review RHS failure separately",
    )
    raw = np.fromfile(path / "failure.f64", "<f8").reshape(SHAPE)
    require(np.isfinite(raw).all(), "nonfinite candidate; needs separate audit")
    x, z, y, index = map(int, np.unravel_index(node, SHAPE[1:-1]))
    stop = {
        "step": it,
        "stage": stage,
        "reason": reason,
        "species": {-1: "both", 0: "elc", 1: "ion"}[s],
        "x": x,
        "z": z,
        "y": y,
        "node": index,
        "cause": None,
        "density": None,
        "u": None,
        "Tpar": None,
        "Tperp": None,
    }
    inner = [a for a in log.splitlines() if a.startswith("INNER_FAIL ")]
    if reason == "radial":
        (item,) = inner
        _, cause, who, loc, i = item.split()
        require(
            cause
            in (
                "input",
                "shared_mass",
                "line_total",
                "anchor",
                "line_precision",
                "roundtrip",
                "conservation",
            )
            and (x, s, 24 * z + y, index) == (0, int(who), int(loc), int(i)),
            "inner rejection location",
        )
        np.testing.assert_array_equal(raw[max(s, 0), x, z, y, index], np.array(values, float))
        stop["cause"] = cause
    else:
        require(
            not inner and reason in ("node", "trace", "projection") and s >= 0,
            "unrecognized terminal",
        )
        if reason == "node":
            reported = score.failure(log, path / "failure.f64", 24, 4, run.LAST * req[4])
            require(
                all(reported[k] == v for k, v in stop.items() if v is not None),
                "wrong rejected node",
            )
            stop.update(reported)
    # Count the entire *unfiltered* proposal. The collar was not necessarily visited.
    n, m, h, p = np.moveaxis(raw, -1, 0)
    par = (n > 0) & (2 * n * (h - p) <= m * m)
    outside = ~positive(raw[:, 1:11])
    stop.update(
        bad_n=int((n <= 0).sum()),
        bad_P=int(((n > 0) & (p <= 0)).sum()),
        bad_Q=int(par.sum()),
        bad_gauss_x0=int((~positive(raw[:, 0])).sum()),
        bad_gauss_x1_10=int(outside.sum()),
    )
    # Diagnose the strength of the constraints. A code is not an infeasibility proof.
    edge = raw[:, 0].transpose(1, 2, 0, 3, 4)
    vertex = req[3] in ("V", "B", "P")
    v = static.E @ edge if vertex else edge
    w = jac[0] @ reference.HATS if vertex else jac[0]
    common = v[..., 0].min(axis=2) * w[:, None, :]
    by_pair = common.reshape(16, 24, 4, 2).sum(-1) / w.reshape(16, 1, 4, 2).sum(-1)
    total = (v * w[:, None, None, :, None]).reshape(16, 24, 2, 4, 2, 4).sum(-2)
    averages = total.sum(-2)
    stop.update(
        min_line_common=float(by_pair.min()),
        min_cell_common=float((common.sum(-1) / w.sum(-1)[:, None]).min()),
        bad_line_totals=int((~positive(total)).sum()),
        bad_cell_totals=int((~positive(averages)).sum()),
        min_x0_n=float(edge[..., 0].min()),
        bad_vertices_x0=int((~positive(static.E @ edge)).sum()),
    )
    return stop


def edges(path, count, density, cuts, scheme):
    raw = np.fromfile(path / "edge.f64", "<f8").reshape(count, 9 * 16 * 24 * 8)
    require(np.isfinite(raw).all(), "edge data")
    a = raw[:, : 8 * 16 * 24 * 8].reshape(count, 2, 16, 24, 8, 4)
    phi = raw[:, 8 * 16 * 24 * 8 :].reshape(count, 16, 24, 8)
    require(positive(a).all(), "bad saved x0 state")
    np.testing.assert_allclose(a[:, 0, ..., 0].mean(-1), density[:, 0], rtol=3e-15, atol=1e-15)
    np.testing.assert_allclose(
        phi[:, 7:10].mean(-1).transpose(0, 2, 1), cuts[:, 0, :, 8:], rtol=3e-15, atol=1e-14
    )
    vertex = static.E @ a
    if scheme in ("V", "B", "P"):
        require(positive(vertex).all(), "x0 lost vertex positivity")
    return a, phi


def check_frame(a, edge, cut, density, jac, trace, metric, edge_phi, *, end_map=None):
    require(
        np.isfinite(a).all() and positive(a).all() and positive(a.mean(axis=-2)).all(),
        "bad full snapshot",
    )
    np.testing.assert_array_equal(a[:, 0], edge)
    np.testing.assert_allclose(a[0, ..., 0].mean(-1), density, rtol=5e-15, atol=1e-15)
    np.testing.assert_allclose(
        a[:, :, 8].mean(-2).transpose(1, 2, 0, 3),
        cut[..., :8].reshape(36, 24, 2, 4),
        rtol=3e-15,
        atol=2e-15,
    )
    z = static.E @ a
    corner = (~positive(z)).any(axis=0)
    modal = cases._basis() @ a / 8
    counts = [(~positive(cases._basis(axis).T @ modal)).any(axis=0) for axis in (1, 2, 4)]
    core = sum(v[:11].sum() for v in counts)
    external = counts[1][11:].sum()
    require(
        int(corner.sum()) == trace["corners"] and sum(v.sum() for v in counts) == trace["faces"],
        "full trace counts",
    )
    require(
        core + external == trace["active_faces"]
        and corner[:11].sum() + external == trace["active_corners"],
        "active traces",
    )
    require(positive((a * jac[None, :, :, None, :, None]).sum(axis=-2)).all(), "bad weighted mean")
    weights = jac[:, :, None, :]
    charge = a[1, ..., 0] - a[0, ..., 0]
    planes = reference.real_corners(jac, metric, charge, free_ends=end_map is not None)
    phi = (planes if end_map is None else end_map(planes)) @ reference.HATS
    np.testing.assert_allclose(phi[0], edge_phi, rtol=5e-11, atol=3e-11)
    np.testing.assert_allclose(
        phi[:, 7:10].mean(-1).swapaxes(1, 2), cut[..., 8:], rtol=5e-11, atol=3e-11
    )
    vol = (0.12 / 36) * (0.18426927174562848 / 24) * ((2 * np.pi - 1e-10) / 16) / 8
    calc = [
        (weights * q).sum() * vol
        for q in (a[0, ..., 0], a[1, ..., 0], a[..., 2].sum(0), 0.5 * charge * phi)
    ]
    np.testing.assert_allclose(
        calc,
        [trace[k] for k in ("number_e", "number_i", "kinetic", "field")],
        rtol=5.0e-11,
        atol=2.0e-13,
    )
    return phi


@dataclass
class Lane:
    req: tuple
    path: Path
    receipt: dict
    times: list
    it: int
    trace: np.ndarray
    density: np.ndarray
    edge: np.ndarray
    phi: np.ndarray
    cuts: np.ndarray
    modes: np.ndarray
    full: np.ndarray
    active: np.ndarray
    stop: dict | None
    radial: list
    inner: dict
    examples: list
    outer: list
    parent: dict


def lane(
    req,
    r,
    folder,
    data,
    geometry,
    *,
    clocks=run.clocks,
    projection=None,
    compact_map=None,
    full_map=None,
):
    _, _, _, scheme, sub = req
    require(compact_map is None or full_map is None, "two field maps")
    # Connection names are independent of the pressure treatment and output layout.
    pressure = "P" if compact_map is not None else "B" if full_map is not None else scheme
    path = folder / run.name(req)
    inputs.guard(path)
    t = clocks(req, data[str(run.paths(req)[2])])
    trace = response.load(path / "trace.csv")
    modes = response.load(path / "modes.csv")
    log = (path / "run.log").read_text()
    (end,) = re.findall(r"^END (\d+) (\d+) (\S+)$", log, re.MULTILINE)
    code, it, elapsed = int(end[0]), int(end[1]), float(end[2])
    require(
        code == r["exit"]
        and 0 < elapsed <= r["elapsed_s"]
        and (code == 0) == (it == (len(t) - 1) * sub),
        "terminal identity",
    )
    seconds(t, it, sub)
    count = 1 + it // sub
    np.testing.assert_array_equal(trace["step"], np.arange(count) * sub)
    np.testing.assert_array_equal(trace["time_s"], t[:count])
    require(
        (trace["min_n"] > 0).all()
        and (trace["min_T"] > 0).all()
        and (np.diff(trace["wall_s"]) > 0).all(),
        "nonpositive save",
    )
    expected = np.arange(0, it + 1, sub // 20)
    if code == 4 and not it % (sub // 20) and it % sub:
        expected = expected[:-1]
    np.testing.assert_array_equal(modes["step"], np.repeat(expected, 2))
    np.testing.assert_array_equal(modes["k"], np.tile([7, 11], len(expected)))
    g = geometry
    jac = chart.nodal(g)[..., 0]
    scale = trace[0]["kinetic"] + trace[0]["field"]
    number = trace[0]["number_e"] + trace[0]["number_i"]
    eq = (
        (trace["kinetic"] + trace["field"] - scale) / scale
        - trace["injection"]
        + trace["loss"]
        - trace["source_phi"]
        + trace["lost_phi"]
    )
    np.testing.assert_allclose(eq, trace["energy_error"], atol=3e-13, rtol=1e-10)
    stop = None
    if code == 3:
        stop = stop_record(path, log, (*req[:3], pressure, sub), it, jac)
    else:
        require(
            "STOP " not in log and "INNER_FAIL " not in log and "PROPOSING 0" in log,
            "spurious rejection",
        )
        if code == 4:
            require(
                it % 10 == 0
                and elapsed >= r["budget_s"]
                and (path / "timeout.f64").stat().st_size == np.prod(SHAPE) * 8,
                "timeout",
            )
    radial, inner, examples = ledgers.radial(
        log, pressure, it, stop, jac, scale, number, projection=projection
    )
    outer, parent = ledgers.outer(log, it, stop, jac, scale)
    full, active = ledgers.history(trace, sub, it, inner, parent)
    require(full[0] and active[0] and (full <= active).all(), "inherited screen")
    cuts = np.fromfile(path / "cuts.f64", "<f8").reshape(count, 36, 24, 11)
    density = np.fromfile(path / "density.f64", "<f8").reshape(count, 36, 16, 24)
    require(
        np.isfinite(cuts).all() and np.isfinite(density).all() and (density > 0).all(),
        "bad snapshots",
    )
    np.testing.assert_allclose(density[:, :, 8], cuts[..., 0], rtol=5e-15, atol=2e-15)
    edge, phi = edges(path, count, density, cuts, pressure)
    initial = np.frombuffer(data[str(run.paths(req)[0])], "<f8", offset=36 * 16 * 20 * 8).reshape(
        2, 36, 16, 24, 8, 6
    )[..., :4]
    frames = {0: initial}
    if compact_map is None and count > 1:
        frames[1] = np.fromfile(path / "handoff.f64", "<f8").reshape(SHAPE)
    if compact_map is None and code == 0:
        frames[count - 1] = np.fromfile(path / "final.f64", "<f8").reshape(SHAPE)
        previous.compare_cut(cuts[-1], path / "final.f64", path / "potential.f64")
    metric = chart.polarization(g)
    start = np.fromfile(path / "origin.f64", "<f8").reshape(SHAPE[1:-1])
    for index, a in frames.items():
        solved = check_frame(
            a,
            edge[index],
            cuts[index],
            density[index],
            jac,
            trace[index],
            metric,
            phi[index],
            end_map=compact_map if compact_map is not None else full_map,
        )
        if not index:
            np.testing.assert_allclose(solved, start, rtol=5e-11, atol=3e-11)
        elif full_map is not None and code == 0 and index == count - 1:
            recorded = np.fromfile(path / "potential.f64", "<f8").reshape(solved.shape)
            np.testing.assert_allclose(solved, recorded, rtol=5e-11, atol=3e-11)
    np.testing.assert_array_equal(start[0], phi[0])
    np.testing.assert_allclose(
        start[:, 7:10].mean(-1).swapaxes(1, 2), cuts[0, ..., 8:], atol=1.0e-14, rtol=2.0e-15
    )
    return Lane(
        req,
        path,
        r,
        t,
        it,
        trace,
        density.swapaxes(2, 3),
        edge,
        phi,
        cuts,
        modes,
        full,
        active,
        stop,
        radial,
        inner,
        examples,
        outer,
        parent,
    )
