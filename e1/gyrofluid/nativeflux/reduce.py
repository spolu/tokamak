"""Matched Gkeyll pair: validate the observation gate separately from the native ledger."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from forecast.exports import digest
from gyrofluid import inputs
from gyrofluid.flux.score import rms
from gyrofluid.nativeflux import account, archive, directions, stages
from gyrofluid.node import waves
from gyrofluid.projected import score
from gyrofluid.slope import resolve
from gyrofluid.spatial.score import ratio, require

PINS = {
    "scores": "ad50ffd90b3a40dbe6afb4238296edd1426681a5d952a254777adcb311c68f68",
    "transfer": "8cf03e25b9e8f4b7f7d72be76b80d1fb74e8ed192bb9b254ff3f63acb8cfeefd",
    "changes": "9500574aa83daa4224e1ac1533fd9e1d8183a07c682a2195eb5a18e3e526baf8",
}


def location(u):
    p = abs(u[..., 0]) ** 2
    result = {
        "x0_share": ratio(p[0].sum(), p.sum()),
        "x01_share": ratio(p[:2].sum(), p.sum()),
        "peak_x": int(p.sum(1).argmax()),
        "peak_z": int(p.sum(0).argmax()),
    }
    for key, v in resolve.radial({}, u[:2], u[:2]):
        if key == "radial":
            result[v["parity"] + "_facing"] = v["facing_fraction"]
    return result


def metrics(snaps, stock, old, tables):
    states = {}
    gains = {}
    resolved = True
    for role, packet in [("observed", snaps), ("stock", stock), ("archive", old)]:
        u, v = [account.multi(stages.harmonic(packet[k][1][:2], 2)) for k in (4, 5)]
        states[role] = (u, v)
        for i, species in enumerate(stages.SPECIES):
            tag = {"role": role, "species": species}
            for k, raw in ((4, u), (5, v)):
                tables["location"].append(
                    tag | {"frame": k, "time_us": packet[k][0] * 1.0e6} | location(raw[i])
                )
            starts = score.vectors(u[i])
            ends = score.vectors(v[i])
            for key in score.SELECT:
                a = starts[key]
                b = ends[key]
                c, h, d = waves.alignment(a, b)
                gain = waves.gain(rms(b), rms(a))
                tables["waves"].append(
                    tag
                    | {
                        "mode": key,
                        "start_rms": rms(a),
                        "end_rms": rms(b),
                        "gain": gain,
                        "cosine": c,
                        "coherence": h,
                        "phase_deg": d,
                    }
                )
                if i == 0 and key == "mean":
                    gains[role] = gain
                    resolved &= gain is not None
    replicated = resolved
    for first, last in [("stock", "observed"), ("archive", "observed"), ("archive", "stock")]:
        for k in (4, 5):
            for i, species in enumerate(stages.SPECIES):
                tag = {"reference": first, "trial": last, "species": species, "frame": k}
                p = score.vectors(states[first][k - 4][i])
                q = score.vectors(states[last][k - 4][i])
                for name in score.SELECT:
                    a, b = p[name], q[name]
                    c, h, d = waves.alignment(b, a)
                    tables["comparisons"].append(
                        tag
                        | {
                            "mode": name,
                            "rel": ratio(rms(b - a), rms(a)),
                            "cosine": c,
                            "coherence": h,
                            "phase_deg": d,
                        }
                    )
                    if first == "archive" and i == 0 and name == "mean":
                        replicated &= c is not None and c >= 0.999
        if first == "archive":
            replicated &= resolved and abs(gains[last] / gains[first] - 1) <= 0.01
    return {"resolved": int(resolved), "archive_wave_pass": int(replicated)}


def compare_fluid(folder, tables):
    inputs.guard(folder)

    def data(name):
        path = folder / (name + ".csv")
        inputs.guard(path)
        require(digest(path) == PINS[name], "changed fluid anchor")
        with path.open() as f:
            return [row for row in csv.DictReader(f) if row["scheme"] == "P"]

    history = data("changes")
    moves = data("transfer")
    scores = data("scores")
    for sub in ("1000", "2000"):
        (row,) = [r for r in scores if r["sub"] == sub]
        require(row["eligible"] == "1", "missing projection")
        (whole,) = [r for r in history if r["sub"] == sub and r["tick"] == "0"]
        denom = float(whole["observed_k11"])
        require(denom > 0, "nonpositive fluid increment")
        for k in range(11):
            selected = {
                r["term"]: float(r["k11"]) / denom
                for r in moves
                if r["sub"] == sub and int(r["tick"]) == k
            }
            table = {
                "sub": int(sub),
                "tick": k,
                "mean_speed": selected["uniform"],
                "background": selected["background"],
                "product": selected["product"],
                "jump": selected["actual"],
            }
            np.testing.assert_allclose(
                table["jump"],
                sum(table[name] for name in ("mean_speed", "background", "product")),
                rtol=1.0e-10,
                atol=1.0e-14,
            )
            tables["projection"].append(table)


def decision(exact, diagnostics):
    pass_book = all(
        diagnostics[k] for k in ("growth_positive", "linear_pass", "flux_pass", "power_pass")
    )
    matched = (
        exact
        and pass_book
        and all(diagnostics[k] for k in ("archive_clock_pass", "archive_wave_pass", "resolved"))
    )
    bg = diagnostics["background"]
    label = "positive" if bg >= 0.1 else "negative" if bg <= -0.1 else "smaller"
    return {
        "exact_control": int(exact),
        "accounting": int(pass_book),
        "matched": int(matched),
        "primary": label if matched else "unresolved",
        "observed_path": label if pass_book else "unresolved",
    } | diagnostics


def save(tables, dest):
    inputs.guard(dest)
    require(not dest.exists(), "need fresh output folder")
    dest.mkdir()
    for key, rows in tables.items():
        require(rows and all(tuple(r) == tuple(rows[0]) for r in rows), "nonrectangular result")
        require(
            all(
                v is None or isinstance(v, str) or np.isfinite(v) for r in rows for v in r.values()
            ),
            "nonfinite result",
        )
        with (dest / (key + ".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def measure(root, folder, pin, fluid, dest):
    inputs.guard(root, folder, fluid, dest, Path(__file__).parent)
    tables = defaultdict(list)
    snapshots, history, stock, log, steps, exact, drift = archive.compare(root, folder, pin, tables)
    gate = metrics(snapshots, stock, history, tables)
    path = folder / "ledger"
    times, dt, counts = stages.interval(path, log, steps, [snapshots[k][0] for k in (4, 5)])
    tables["interval"].append(counts)
    diagnostics = account.check_blocks(
        path, times, dt, snapshots, log, tables, analyze=directions.kinetic
    )
    gate.update(archive_clock_pass=int(drift <= 1.0e-8))
    compare_fluid(fluid, tables)
    directions.projected(
        root / "gfpenalty",
        {"observed": snapshots, "stock": stock, "archive": history},
        location,
        tables,
    )
    tables["decision"].append(decision(exact, gate | diagnostics))
    save(tables, dest)
    return dict(tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder", "pin", "fluid", "dest"):
        p.add_argument(key, type=str if key == "pin" else Path)
    args = p.parse_args()
    measure(args.root, args.folder, args.pin, args.fluid, args.dest)
