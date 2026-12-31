"""Verify the program, restart packet, exact clocks, accepted-step ledger and cut layout."""

import hashlib
import json
import re
import tarfile

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.atlas import panel, run
from gyrofluid.geometric import chart
from gyrofluid.ladder.cases import verify
from gyrofluid.positive import ledger
from gyrofluid.spatial import score
from gyrofluid.spatial.score import require

REV = "425905618978fa047baa703db448546911f9a04c"
PROGRAM = "9388d7ac8f7769beef68ff53033493f5f3835592e434abca5f45abdd1378521a"


def checked(root, prior, job):
    inputs.guard(root, prior, job)
    plan, proof, folder = response.checked(job, {REV})
    files = plan["files"]
    data = panel.prepare(root, prior)
    payload = {k: hashlib.sha256(v).hexdigest() for k, v in data.items()}
    code = "".join(files[k] for k in sorted(files) if k not in data)
    require(
        hashlib.sha256(code.encode()).hexdigest() == PROGRAM
        and {k: v for k, v in files.items() if k.startswith(("input/", "geometry/"))} == payload,
        "wrong implementation or restart",
    )
    with tarfile.open(job / "bundle.tgz", "r:gz") as ar:
        seen = {t.name: hashlib.file_digest(ar.extractfile(t), "sha256").hexdigest() for t in ar}
        require(seen == files and len(ar.getmembers()) == len(files), "bundle members")
    require({p.name for p in folder.iterdir()} == {run.name(j) for j in run.PANEL}, "lane roster")
    # Thread progress messages may interleave. The single preflight and final header,
    # four independent receipts and all member hashes are the authority.
    log = (folder.parent / "worker.log").read_text().splitlines()
    require(re.fullmatch(r"preflight [0-9a-f]{64}", log[0]) is not None, "failed build")
    binary = log[0].split()[1]
    result = {}
    codes = []
    for req in run.PANEL:
        here = folder / run.name(req)
        inputs.guard(here)
        r = json.loads((here / "receipt.json").read_bytes())
        c = r["exit"]
        require(
            tuple(r["request"]) == req
            and r["binary"] == binary
            and 0 < r["elapsed_s"] <= r["budget_s"] + 100
            and 0 < r["budget_s"] <= run.LIMIT
            and r["inputs"] == [files[str(f)] for f in run.paths(req)],
            "request receipt",
        )
        require(
            c in (0, 3, 4)
            and set(r["outputs"]) == run.outputs(c)
            and {p.name for p in here.iterdir()} == run.outputs(c) | {"receipt.json"},
            "disposition files",
        )
        for f, h in r["outputs"].items():
            require(run.digest(here / f) == h, "file receipt")
        result[req] = r
        codes.append(c)
    require(
        log[-1] == "terminal " + " ".join(map(str, codes))
        and proof["exit"] == int(any(codes)) == int((folder.parent / "status").read_text()),
        "worker status",
    )
    return folder, data, result


def seconds(t, steps):
    j, r = divmod(steps, run.SUB)
    require(0 <= steps <= (len(t) - 1) * run.SUB, "step clock")
    return t[j] + (t[j + 1] - t[j]) * r / run.SUB if r else t[j]


def compare_cut(raw, field, potential):
    state = np.fromfile(field, "<f8").reshape(2, 36, 16, 24, 8, 4)
    phi = np.fromfile(potential, "<f8").reshape(36, 16, 24, 8)
    require(np.isfinite(state).all() and np.isfinite(phi).all(), "nonfinite saved state")
    q = state[:, :, 8].mean(-2).transpose(1, 2, 0, 3)
    np.testing.assert_allclose(q, raw[..., :8].reshape(36, 24, 2, 4), rtol=3e-15, atol=2e-15)
    np.testing.assert_allclose(
        phi[:, 7:10].mean(-1).swapaxes(1, 2), raw[..., 8:], rtol=4e-15, atol=5.0e-12
    )
    density = state[0, ..., 0].mean(-1)
    return float(np.sqrt(np.mean((density - density.mean(axis=-1, keepdims=True)) ** 2)))


def clocks(trace, t, it):
    rows = np.arange(0, it + 1, run.SUB)
    np.testing.assert_array_equal(trace["step"], rows)
    np.testing.assert_array_equal(trace["time_s"], t[: len(rows)])
    require(
        np.all(trace["min_n"] > 0)
        and np.all(trace["min_T"] > 0)
        and np.all(np.diff(trace["wall_s"]) > 0),
        "saved state",
    )
    for k in ("stage_corners", "stage_active", "moved", "exchange"):
        require(trace[0][k] == 0 and (np.diff(trace[k]) >= 0).all(), "cumulative ledger")
    require((trace["stage_corners"] >= trace["stage_active"]).all(), "stage ordering")
    scale = trace[0]["kinetic"] + trace[0]["field"]
    error = (
        (trace["kinetic"] + trace["field"] - scale) / scale
        - trace["injection"]
        + trace["loss"]
        - trace["source_phi"]
        + trace["lost_phi"]
    )
    np.testing.assert_allclose(error, trace["energy_error"], atol=2.0e-13, rtol=2.0e-10)
    return scale


def status(trace, job):
    """Prior failures are irrevocable. Cold and perturbed starts are not pooled."""
    previous = job[:2] == ("00222", "radial")
    return tuple(
        np.logical_not(
            np.logical_or.accumulate(previous | (trace[a] > 0) | (trace[b] > 0) | (trace[c] > 0))
        )
        for a, b, c in (
            ("stage_corners", "faces", "corners"),
            ("stage_active", "active_faces", "active_corners"),
        )
    )


def footprint(path, stop, jac):
    """Post hoc: scan the rejected proposal, not just its first reported location."""
    raw = np.fromfile(path, "<f8").reshape(2, 36, 16, 24, 8, 4)
    require(np.isfinite(raw).all(), "nonfinite raw proposal")
    n, m, h, p = np.moveaxis(raw, -1, 0)
    bad = (n > 0) & (2 * n * (h - p) <= m * m)
    s = int(stop["species"] == "ion")
    x, z, y = [stop[k] for k in ("x", "z", "y")]
    cell = raw[s, x, z, y]

    def temperature(weights):
        a, b, c, d = np.average(cell, axis=0, weights=weights)
        return 100 * (2 * (c - d) / a - (b / a) ** 2) if a > 0 else None

    return {
        "bad_density": int((n <= 0).sum()),
        "bad_perp": int(((n > 0) & (p <= 0)).sum()),
        "bad_par": int(bad.sum()),
        "bad_par_ion_x0": int(bad[1, 0].sum()),
        "cell_Tpar_eV": temperature(None),
        "weighted_cell_Tpar_eV": temperature(jac[x, z]),
    }


def lane(root, prior, folder, req, r, packet):
    sid, arm, first, last = req
    here = folder / run.name(req)
    old = prior / "fetched/out" / f"{sid}_24_{first - 1}_{arm}_4_1000"
    inputs.guard(here, old)
    t = run.clocks(req, packet[str(run.paths(req)[2])])
    trace = response.load(here / "trace.csv")
    log = (here / "run.log").read_text()
    (end,) = re.findall(r"^END (\d+) (\d+) (\S+)$", log, re.MULTILINE)
    code, it, elapsed = int(end[0]), int(end[1]), float(end[2])
    require(
        code == r["exit"]
        and 0 <= elapsed <= r["elapsed_s"]
        and (code == 0) == (it == run.SUB * (last - first)),
        "end of lane",
    )
    scale = clocks(trace, t, it)
    full, active = status(trace, req)
    cut = np.fromfile(here / "cuts.f64", "<f8").reshape(len(trace), 36, 24, 11)
    require(np.isfinite(cut).all(), "raw cuts")
    np.testing.assert_allclose(
        np.fromfile(here / "origin.f64", "<f8"),
        np.fromfile(old / "potential.f64", "<f8"),
        rtol=0,
        atol=5.0e-12,
    )
    rms = compare_cut(cut[0], old / "final.f64", old / "potential.f64")
    np.testing.assert_allclose(rms, trace[0]["ne_rms"], atol=2.0e-15)
    past = response.load(old / "trace.csv")[-1]
    for k in ("number_e", "number_i", "kinetic", "field", "min_n", "min_T"):
        np.testing.assert_allclose(trace[0][k], past[k], rtol=1.0e-10, atol=2.0e-14)
    for k in ("corner", "face"):
        require(
            trace[0][k + "s"] == past["bad_" + k]
            and trace[0]["active_" + k + "s"] == past["actual_" + k],
            "prior trace flags",
        )
    stop = None
    if code == 0:
        rms = compare_cut(cut[-1], here / "final.f64", here / "potential.f64")
        np.testing.assert_allclose(rms, trace[-1]["ne_rms"], atol=3.0e-15)
    elif code == 3:
        stop = score.failure(log, here / "failure.f64", 24, 4, run.SUB * (last - first))
        require(stop["step"] == it, "failure step")
    else:
        require(
            it % 10 == 0
            and elapsed >= r["budget_s"]
            and (here / "timeout.f64").stat().st_size == run.N * 8 * 8,
            "budget stop",
        )
    g, *_ = verify(root, sid)
    jac = chart.nodal(g)[..., 0]
    records, examples = ledger.read(log, 4, 24, it, stop is None, jac, stop)
    if stop:
        stop.update(footprint(here / "failure.f64", stop, jac))
    action = ledger.activity(records, scale)
    for k, key in (
        ("stage_corners", "corner"),
        ("stage_active", "active"),
        ("exchange", "exchange"),
        ("moved", "moved"),
    ):
        require(trace[-1][k] <= action[key] + 1e-12, "stage ledger not cumulative")
        if it % run.SUB == 0:
            np.testing.assert_allclose(trace[-1][k], action[key], atol=1e-12, rtol=1e-12)
    for event, key in (("strict_step", "stage_corners"), ("hybrid_step", "stage_active")):
        point = action[event]
        np.testing.assert_array_equal(
            trace[key] > 0, trace["step"] > (point if point is not None else it)
        )
    return trace, cut, full, active, seconds(t, it), stop, action, records, examples
