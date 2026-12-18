"""Independent checks of the E0 validation cutouts, transport and late-window support."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from e0 import floor, moment9, scorecard
from e0.fetch import atomic
from e0.manifest import PIN, digest
from e0.physics import EV
from e0.reference import LOCATIONS, WINDOW
from e0.review import check, read


def diagnostics(data):
    """Independent integration: average each binormal trace first, then time."""
    weight = data["weight"]

    def avg(a):
        return np.einsum("tly,ly->l", a, weight) / len(a)

    out = {}
    for key in (*floor.SIGNALS, "Gammae", "Gammai"):
        x = data[key]
        mu = avg(x)
        out[key] = mu.tolist()
        out[key + "_rms"] = np.sqrt(avg((x - mu[:, None]) ** 2)).tolist()
    for s in floor.SPECIES:
        t, g = data["T" + s], data["Gamma" + s]
        out["Q" + s] = (1.5 * EV * avg((t - avg(t)[:, None]) * (g - avg(g)[:, None]))).tolist()
    return out


def interval(data, start, width):
    """Never slide a window or compare through a solver switch."""
    sl = slice(start, start + width)
    frames, times, revisions = (data[key][sl] for key in ("frame", "time_s", "revision"))
    result = {
        "frames": [int(frames[0]), int(frames[-1])],
        "time_s": [float(times[0]), float(times[-1])],
        "final_revision": bool(np.all(revisions == data["revision"][-1])),
    }
    if len(frames) != width or np.any(np.diff(frames) != 1) or len(set(revisions)) != 1:
        return {**result, "inconclusive": "nonconsecutive frames or mixed revisions"}
    core = {k: data[k][sl] for k in (*floor.SIGNALS, "Gammae", "Gammai")}
    result["core"] = diagnostics({**core, "weight": data["weight"]})
    x = data["moment9"][sl]
    counts = moment9.nonpositive(x).sum(axis=(0, 2, 3))
    result["nonpositive"] = counts.tolist()
    if not counts[:2].any():
        fields = moment9.diagnostics(x, data["exb_x"][sl], data["grad_b_x"])
        result["moment9"] = diagnostics({**fields, "weight": data["weight"]})
    return result


def windows(data):
    n = len(data["frame"])
    check(n >= 3 * WINDOW, "Insufficient support for the late-window check")
    return {
        "startup": interval(data, 0, WINDOW // 2),
        "100us": [interval(data, n - j * (WINDOW // 2), WINDOW // 2) for j in range(6, 0, -1)],
        "200us": [interval(data, n - j * WINDOW, WINDOW) for j in range(3, 0, -1)],
    }


def compare(ref):
    """Moment-based ratios versus native diagnostics on the same A+B samples."""
    recovered = floor.moment_run(ref)
    if "Te" not in recovered:
        return {"inconclusive": "nonpositive paired density"}
    out = {}
    for s in floor.SPECIES:
        for field in ("n", "u", "Tpar", "Tperp", "T", "Gamma", "thermal"):
            key = field + s
            true = ref[key]
            rms = float(np.sqrt(np.mean(true**2)))
            rmse = float(np.sqrt(np.mean((true - recovered[key]) ** 2)))
            out[key] = {"rmse": rmse, "rms": rms, "relative": rmse / rms if rms else None}
    return out


def verify_windows(sid, cuts, scores):
    for key in ("core", "moment9"):
        pairs = scores[key]["runs"]
        if sid not in pairs:
            check(sid in scores[key]["inconclusive_physics"], "Unreported missing pair")
            continue
        for side, window in zip(("A", "B"), cuts["200us"][-2:], strict=True):
            check(window["final_revision"] and key in window, "Invalid paired window")
            for i, location in enumerate(LOCATIONS):
                measures = pairs[sid][location][side]
                for name, values in window[key].items():
                    if name in ("Gammae_rms", "Gammai_rms"):
                        continue
                    check(
                        np.isclose(values[i], measures[name], rtol=1e-8, atol=1e-22),
                        f"Independent diagnostic mismatch: {sid} {location} {side} {name}",
                    )


def audit(folder, sid, scores):
    path = folder / "summary"
    receipt = read(folder / "checked.json")
    check(
        digest(path / "stability.npz") == receipt["stability_sha256"]
        and digest(path / "reference.npz") == receipt["reference_sha256"]
        and digest(path / "report.json")
        == scores["validation_reports"][sid]
        == receipt["report_sha256"],
        "Changed validation evidence",
    )
    run, ref = floor.load(path / "reference.npz", validation=True)
    check(run == sid and str(ref["report_hash"]) == receipt["report_sha256"], "Wrong reference")
    index = read(path / "core-index.json")
    check(
        digest(path / "core-index.json")
        == read(path / "report.json")["exports"]["core"]["files"]["index.json"]["sha256"],
        "Changed index",
    )
    with np.load(path / "stability.npz", allow_pickle=False) as src:
        data = {k: src[k] for k in src.files}
    check(str(data["id"]) == sid, "Wrong stability run")
    for key in ("frame", "time_s", "revision"):
        check(np.array_equal(data[key], index[key]), "Wrong stability clock")
    for key in ("moment9", "exb_x", "Gammae", "Gammai", *floor.SIGNALS):
        check(np.array_equal(data[key][-2 * WINDOW :], ref[key]), "Changed cut: " + key)
    for key in ("weight", "grad_b_x"):
        check(np.array_equal(data[key], ref[key]), "Changed geometry: " + key)
    cuts = windows(data)
    verify_windows(sid, cuts, scores)
    return {"windows": cuts, "moment9_vs_native": compare(ref)}


def check_panel(summaries, scores):
    _, ids, _ = scorecard.cohorts()
    check(
        scores["manifest_sha256"] == PIN and set(scores["validation_reports"]) == set(ids),
        "Wrong panel",
    )
    return {sid: audit(summaries / sid, sid, scores) for sid in ids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path)
    parser.add_argument("out", type=Path, help="Existing scorecard output directory")
    args = parser.parse_args()
    src = args.out / "validation.json"
    dst = args.out / "stability.json"
    if dst.exists():
        raise FileExistsError(dst)
    scores = json.loads(src.read_bytes())
    check(scores["training_sha256"] == digest(args.out / "train32.json"), "Training evidence changed")
    result = check_panel(args.summaries, scores)
    atomic(dst, {"validation_sha256": digest(src), "runs": result})


if __name__ == "__main__":
    os.umask(0o077)
    main()
