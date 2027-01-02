"""Read saved E10 and E5 diagnostics. Never launch, predict or align different clocks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from forecast import exports
from freerun import startup_metrics
from gyrofluid import inputs, response
from gyrofluid.atlas import overlay, profiles
from gyrofluid.inner.run import name
from gyrofluid.kinetic.measure import SCALES
from gyrofluid.ladder.cases import verify
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import require

# The three single-fit references use different criteria: cold sites, warm
# eligibility and short forecasts. Deep XL also has the two shaping-pilot runs.
FITS = {
    "xxl-1.6m": ("XXL MSE", "9e1680e3764fd9bfa1012e7fc26fd2af656b44a5e5ecb576d1d6ef9fc00b7d75"),
    "relative": (
        "XXL relative L2",
        "214dcb494a870410e5692247d39b78a5870b5c5ed2fc954615cf6e994241a773",
    ),
    "xxl-d12-relative-b8": (
        "Deep XXL relative L2",
        "9492486d2b26ef7178c9053669cebd24be50708e4e620f8a8f03c4484ad207c6",
    ),
    "dxl-mse": ("Deep XL MSE", inputs.TERMINAL),
}
PILOT = "8804cbdd25ef4f94891e7d901002c05271993370d72faf499860f3ef906fc379"
FLUID = {
    "node": (
        "9fdc788516d7faf0d771d9b25aae300260e617c8",
        "5caece0e0438f5938fae183d8ae881a32947a2dea625aadb4f6299d0000704f4",
        "80242b776312019fffc0b1dd9b4dae2a9c8990650eb5291758721afae96ff928",
    ),
    "projected": (
        "92f6253e1d812a797c9d54ce686905beff8c485f",
        "5f338e6245a1ce05f02edf98a16b6c154c4ca4bbda8ee0be8b0b33467bd48d2b",
        "6750a5f0a3fca538bf335ba627ccbbfd168e9647a8c277bb86bff8788d31371d",
    ),
}
KEYS = tuple(m["key"] for m in profiles.METRICS)
UNITS = np.array([1.0e18, 1.0, 1.0, 1.0e20, 1.0e3, 1.0e3])[:, None]
DOC = exports.SPLIT.parent / "results/E10/gyrofluid"


def guarded(*paths):
    inputs.guard(
        *paths,
        *(p.resolve() for p in paths),
        Path(__file__).parent,
        DOC / "comparison",
        exports.SPLIT,
    )


def score(truth, predicted):
    """Six L1 ratios on complete profiles only. One invalid density blocks that radius."""
    a, b = (np.asarray(v, dtype=float) for v in (truth, predicted))
    require(
        a.shape == b.shape == (6, 34) and np.isfinite(a).all() and not np.isinf(b).any(),
        "invalid profiles",
    )
    missing = np.isnan(b)
    require((missing.any(0) == missing.all(0)).all(), "partial radius")
    den = np.abs(a).sum(1)
    return [
        float(d / t) if t and np.isfinite(d) else None
        for d, t in zip(np.abs(b - a).sum(1), den, strict=True)
    ]


def panel(case, mode, times, ref, models):
    require(mode in ("node", "projected", "pilot", "age", "warm", "tail"), "unknown comparison")
    require(
        len(times) == (1 if mode in ("projected", "node") else 100)
        and np.all(np.diff(times) > 0)
        and np.isfinite(times).all(),
        "invalid window",
    )
    return {
        "id": case.sid,
        "k": case.kappa,
        "delta": case.delta,
        "mw": case.power,
        "mode": mode,
        "start": float(times[0] * 1.0e6),
        "end": float(times[-1] * 1.0e6),
        "truth": ref,
        "models": models,
        "errors": {key: score(ref, v) for key, v in models.items()},
    }


def result(root, pin):
    path = root / "w01/result.json"
    marker = path.with_name("complete.json")
    guarded(path, marker)
    receipt = json.loads(marker.read_bytes())
    record = json.loads(path.read_bytes())
    require(
        pin == exports.digest(path) == receipt["result_sha256"]
        and record["status"] == receipt["status"] == "complete"
        and record["revision"] == receipt["revision"]
        and record["error"] is None,
        "unverified result",
    )
    return record["artifacts"]


def estimates(z, stem):
    require(tuple(z["metrics"]) == startup_metrics.METRICS, "wrong diagnostic order")
    ix = [startup_metrics.METRICS.index(k) for k in KEYS]
    bad = z[stem + "_invalid"]
    require(bad.shape == (6, 34) and (bad >= 0).all(), "invalid support")
    invalid = bad[:2].any(0)
    data = z[stem + "_values"][ix] / UNITS
    require(
        np.isnan(data[:, invalid]).all() and np.isfinite(data[:, ~invalid]).all(),
        "inconsistent gap",
    )
    return [
        [None if skip else float(v) for skip, v in zip(invalid, row, strict=True)] for row in data
    ]


def validation(roots):
    """Match reference values, validation markers and native time/revision arrays across fits."""
    require(len(roots) == len(FITS), "model count")
    clocks = {}
    windows = {}
    reference = {}
    data = {}
    for (model, (label, pin)), root in zip(FITS.items(), roots, strict=True):
        files = result(root, pin)

        def evidence(key, root=root, files=files, model=model):
            name = model + "/" + key
            path = root / "post/evidence" / name
            guarded(path)
            exports.verify_file(path, files[name])
            return path

        identity = json.loads(evidence("identity.json").read_bytes())
        terminal = json.loads(evidence("selection.json").read_bytes())["terminal"]
        require(identity["panel"] == "train220" and terminal["step"] == 400000, "wrong endpoint")
        for case, marker in zip(
            exports.cohort("validation"), identity["settings"]["validation_markers"], strict=True
        ):
            sid = case.sid
            info = json.loads(evidence("physics/" + sid + ".json").read_bytes())
            require(
                info["sid"] == sid
                and info["checkpoint_sha256"] == terminal["checkpoint_sha256"]
                and not info["cold"]["failure"],
                "wrong trajectory",
            )
            with np.load(evidence("metrics/" + sid + ".npz"), allow_pickle=False) as z:
                n = len(z["frame"])
                require(
                    n >= 500
                    and info["cold"]["steps"] == n - 1
                    and str(z["marker"]) == marker
                    and str(z["sid"]) == sid
                    and np.array_equal(z["cells"], np.arange(1, 35))
                    and np.array_equal(z["frame"], np.arange(n)),
                    "bad validation run",
                )
                clock = (marker, *(z[k].tobytes() for k in ("frame", "time_s", "revision")))
                require(clocks.setdefault(sid, clock) == clock, "different observations")
                for mode in ("tail", "warm", "age"):
                    w = info["windows"][mode]
                    first = 400 if mode == "age" else n - 100
                    require(
                        not w["failure"] and w["steps"] == 100 and w["start"] == first,
                        "missing window",
                    )
                    data[sid, mode] = case, first, z["time_s"][first : first + 100]
                    ref = estimates(z, mode + "_B")
                    require(
                        reference.setdefault((sid, first), ref) == ref, "different reference values"
                    )
                    windows.setdefault((sid, mode), {})[label] = estimates(z, mode + "_C")
    return [
        panel(c, mode, t, reference[sid, first], windows[sid, mode])
        for (sid, mode), (c, first, t) in data.items()
    ]


def fluid(job, study):
    revision, pin, errors = FLUID[study]
    table = DOC / study / "errors.csv"
    guarded(job, job / "verified.json", table)
    require(
        exports.digest(job / "verified.json") == pin and exports.digest(table) == errors,
        "changed archive or scores",
    )
    out = response.checked(job, {revision})[2]
    with table.open() as f:
        rows = {
            (r["run"], r["arm"], r["scheme"], int(r["frame"]), r["metric"]): r
            for r in csv.DictReader(f)
            if r["sub"] == "2000"
        }
    return out, rows


def cuts(source, case, arm, origin, scheme, size):
    req = (case.sid, arm, origin, scheme, 2000)
    folder = source / name(req)
    guarded(folder, folder / "cuts.f64", folder / "trace.csv")
    r = json.loads((folder / "receipt.json").read_bytes())
    require(r["request"] == list(req) and r["exit"] == 0, "incomplete run")
    for path in ("cuts.f64", "trace.csv"):
        require(exports.digest(folder / path) == r["outputs"][path], "changed output")
    trace = response.load(folder / "trace.csv")
    require(
        len(trace) == size and np.array_equal(trace["step"], np.arange(size) * 2000),
        "missing clock",
    )
    return trace["time_s"], np.fromfile(folder / "cuts.f64", dtype="<f8").reshape(size, 36, 24, 11)


def snapshot(case, source, mode, tables, geometry, frame, time, reference, models, hold):
    def reduce(f):
        return profiles.reduce(f, geometry)["profile"]

    ref = reduce(reference[None])
    forecasts = {}
    for scheme, (clock, a) in models.items():
        i = frame - (4 if mode == "projected" else 0)
        require(time == clock[i], "clock mismatch")
        model = reduce(overlay.plane(a[i : i + 1]))
        values = score(ref, model)
        for k, b in zip(KEYS, values, strict=True):
            row = tables[case.sid, source, scheme, frame, k]
            require(
                row["physical"] == row["active"] == "1"
                and row["support"] == "34"
                and float(row["time_us"]) == time * 1e6,
                "invalid fluid comparison",
            )
            expected = float(row["relative_l1"]) if row["relative_l1"] else None
            require(
                (expected is None and b is None)
                or (
                    expected is not None
                    and b is not None
                    and np.isclose(b, expected, rtol=2e-10, atol=1e-14)
                ),
                "different fluid score",
            )
        forecasts["Projected P" if scheme == "P" else "Shared nodes N"] = model
    forecasts["Initial Gkeyll profile"] = hold
    return panel(case, mode, [time], ref, forecasts)


def pilots(root, projected, node, shaping):
    p, pr = fluid(projected, "projected")
    n, nr = fluid(node, "node")
    files = result(shaping, PILOT)
    late = {c["id"]: c for c in profiles.archive(root)}
    series = []
    for case in exports.cohort("pilot"):
        sid = case.sid
        if sid not in ("00194", "00222"):
            continue
        _, snaps = cases.load(root, sid, 24)
        _, (frames, clock, _), state, geo = verify(root, sid)

        def replay(frame, snaps=snaps):
            time, dg = snaps[frame]
            return time, dg[..., 0] * SCALES[:, None, None, None]

        if sid == "00194":
            pair = {s: cuts(p, case, "radial", 4, s, 2) for s in ("P", "N")}
            hold = profiles.reduce(replay(4)[1][None], geo)["profile"]
            series.append(snapshot(case, "radial", "projected", pr, geo, 5, *replay(5), pair, hold))
        cold = {"N": cuts(n, case, "cold", 0, "N", 17)}
        hold = profiles.reduce(replay(0)[1][None], geo)["profile"]
        for f in range(1, 17):
            time, ref = replay(f) if f == 1 else (clock[f], state(f)[:9])
            series.append(snapshot(case, "cold", "node", nr, geo, f, time, ref, cold, hold))
        key = "stats/" + sid + ".npz"
        file = shaping / "w01" / key
        marker = root / "h1/receipts" / case.prefix / exports.MARKER
        guarded(file, marker)
        exports.verify_file(file, files[key])
        last = int(frames[-1])
        times = clock[-100:]
        require(
            last < 1000 and np.array_equal(frames[-100:], np.arange(last - 99, last + 1)),
            "unmatched pilot tail",
        )
        with np.load(file, allow_pickle=False) as z:
            require(
                str(z["sid"]) == sid
                and str(z["marker"]) == exports.digest(marker)
                and int(z["valid"]) == 1000
                and int(z["matched_end"]) == int(z["endpoint"]) == last
                and str(z["checkpoint"]) == inputs.CHECKPOINT
                and str(z["prediction"]) == files["pred/" + sid + ".npy"]["sha256"],
                "unmatched model",
            )
            model = estimates(z, "matched")
        truth = late[sid]
        np.testing.assert_allclose(
            [truth["first_us"], truth["last_us"]], times[[0, -1]] * 1e6, atol=0.005, rtol=0
        )
        series.append(panel(case, "pilot", times, truth["profile"], {"Deep XL MSE": model}))
    return series


def aggregate(items):
    """Report validation medians only for full support. Otherwise bound missing L1s."""
    rows = []
    for mode in ("tail", "warm", "age"):
        batch = [item for item in items if item["mode"] == mode]
        require(len(batch) == len({r["id"] for r in batch}) == 16, "incomplete validation panel")
        for model, _ in FITS.values():
            for i, k in enumerate(KEYS):
                v = [r["errors"][model][i] for r in batch]
                good = [x for x in v if x is not None]
                missing = 16 - len(good)
                low = np.median([*good, *([0.0] * missing)])
                high = np.median([*good, *([np.inf] * missing)])
                rows.append(
                    {
                        "mode": mode,
                        "model": model,
                        "metric": k,
                        "complete": len(good),
                        "lower": low,
                        "upper": high if np.isfinite(high) else None,
                    }
                )
    return rows


def pilot_scores(items):
    for item in items:
        if item["mode"] not in ("projected", "node", "pilot"):
            continue
        for model, errors in item["errors"].items():
            yield {
                "run": item["id"],
                "mode": item["mode"],
                "first_us": item["start"],
                "last_us": item["end"],
                "model": model,
                **dict(zip(KEYS, errors, strict=True)),
            }


def build(root, projected, node, shaping, roots, output):
    guarded(root, projected, node, shaping, *roots, output)
    require(
        output.resolve().is_relative_to(root.resolve()) and not output.exists(),
        "need fresh private directory",
    )
    items = pilots(root, projected, node, shaping) + validation(roots)
    require(len(items) == 83, "wrong comparison roster")
    rows = aggregate(items)
    output.mkdir(mode=0o700)
    for filename, records in [("validation.csv", rows), ("pilots.csv", list(pilot_scores(items)))]:
        with (output / filename).open("x") as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(records)
    payload = {"x": profiles.X, "metrics": profiles.METRICS, "items": items}
    template = (DOC / "comparison/view.html").read_text()
    require(template.count("__DATA__") == 1, "template")
    html = template.replace(
        "__DATA__",
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace(
            "<", "\\u003c"
        ),
    )
    guarded(output, output / "index.html")
    with (output / "index.html").open("x") as f:
        f.write(html)
    print(len(items), "comparisons;", len(rows), "validation summaries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "projected", "node", "shaping", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "fits", nargs=len(FITS), help="ordered roots: " + ", ".join(FITS), type=Path
    )
    a = parser.parse_args()
    build(a.root, a.projected, a.node, a.shaping, a.fits, a.output)
