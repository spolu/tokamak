"""Revisit Figure 2 from archived Gkeyll fields and verified E3 forecasts. No inference."""

import argparse
import os
from pathlib import Path

import numpy as np
from forecast import data
from forecast.exports import cohort, verify_file
from freerun import fidelity, inputs, radial, score, setup

from e0 import floor, moment9

from ..fidelity import write

HERE = Path(__file__).parent
FOCUS = "00254"
PROFILE_RUNS = (FOCUS, "00252")
SITES = (5, 10, 15)
N = inputs.STEPS


def sign(series, info):
    if info["under_sampled"] or info["drift_flag"]:
        return "unresolved"
    if abs(series.mean()) <= 2 * info["block_se"]:
        return "unresolved"
    return "positive" if series.mean() > 0 else "negative"


def measure(fields, geo, case, source, profiles):
    # The input baseline averages only the four observed frames. Repeating them
    # 25 times gives the same mean, not 100 independent observations.
    if len(fields) != (4 if source == "input" else N):
        raise ValueError("Wrong window length")
    cells = np.arange(5, 24) if case.sid in PROFILE_RUNS else np.array(SITES)
    plane = radial.midplane(fields, geo, cells)
    d = moment9.diagnostics(plane.fields, plane.exb, plane.grad_b)
    t, par, perp = [(d[k] * plane.weight).sum(axis=-1) for k in ("Ti", "Tpari", "Tperpi")]
    np.testing.assert_allclose(t, (par + 2 * perp) / 3, rtol=1e-12)
    edge, low, outer = np.searchsorted(cells, SITES)
    drop = t[:, edge] - t[:, low]
    h, hp, ht = [x[:, outer] - x[:, low] for x in (t, par, perp)]
    np.testing.assert_allclose(h, (hp + 2 * ht) / 3, atol=1e-10)
    if case.sid in PROFILE_RUNS:
        for j, cell in enumerate(cells):
            profiles.append(
                {
                    "run": case.sid,
                    "source": source,
                    "cell": cell,
                    "x_cm": (cell - 11.5) / 3,
                    "Ti": t[:, j].mean(),
                    "Tpar": par[:, j].mean(),
                    "Tperp": perp[:, j].mean(),
                }
            )
    blocks = h.reshape(5, 20).mean(axis=1) if source != "input" else [None] * 5
    row = dict(
        run=case.sid,
        kappa=case.kappa,
        delta=case.delta,
        power_MW=case.power,
        source=source,
        D=drop.mean(),
        H=h.mean(),
        Hpar=hp.mean(),
        Hperp=ht.mean(),
        **{f"H_block_{j}": v for j, v in enumerate(blocks, 1)},
    )
    for key, series in (("D", drop), ("H", h)):
        check = floor.block_check(series) if source != "input" else {}
        row[key + "_sign"] = sign(series, check) if check else None
        for name in ("block_se", "under_sampled", "drift_flag"):
            row[f"{key}_{name}"] = check.get(name)
    return row


def export(receipts, full, predictions, evidence, pilot, out, *, cached=False):
    def guard():
        for path in (receipts, full, predictions, evidence, pilot, out, Path.cwd()):
            if any(os.path.lexists(p / "HOLD") for p in (path, *path.parents)):
                raise RuntimeError("Analysis held")

    guard()
    setup.frozen()
    files, _, _ = fidelity.evidence(evidence)
    panel = inputs.prepare(receipts)
    scales = panel.scales.fields
    cases = cohort("validation")
    proofs = fidelity.tails(full, cases) if cached else {}
    rows, profiles = [], []
    for case, marker in zip(cases, panel.validation, strict=True):
        guard()
        run = fidelity.window(receipts, full, case, marker, proofs.get(case.sid))
        with np.load(receipts / case.prefix / "core/geometry.npz", allow_pickle=False) as g:
            geo = dict(g)
        for key, fields in (
            ("A", run.fields[-2 * N : -N]),
            ("input", run.fields[-N - 4 : -N]),
            ("B", run.fields[-N:]),
        ):
            rows.append(measure(fields, geo, case, key, profiles))
        for size in ("m", "l", "xl") if case.sid == FOCUS else ("xl",):
            for budget in ("400k", "1m"):
                name = f"faft-zero-{size}-{budget}"
                k = f"{name}/{case.sid}.npz"
                meta = files[k]
                verify_file(predictions / k, {"bytes": meta["size"], "sha256": meta["sha256"]})
                with np.load(predictions / k, allow_pickle=False) as rec:
                    z, reason = score.unpack(rec, run, name)
                if reason:
                    raise ValueError("Incomplete historical replay")
                fields = z * scales.std[:, None, None, None] + scales.mean[:, None, None, None]
                rows.append(measure(fields, geo, case, name, profiles))
    # All four powers at the closest available training shape, not holdout scores.
    for case in cohort("pilot"):
        if (case.kappa, case.delta) != (1.7, 0.6):
            continue
        guard()
        run = data.load(pilot, case)
        if run.marker_sha256 != inputs.inspect(receipts, case)[0]:
            raise ValueError("Wrong training example")
        inputs.origin(run.frame, run.time_s, run.revision)
        with np.load(receipts / case.prefix / "core/geometry.npz", allow_pickle=False) as g:
            rows.append(measure(run.fields[-N:], g, case, "train-B", profiles))
    if len(rows) != 88 or len(profiles) != (9 + 5) * 19:
        raise ValueError("Incomplete panel")
    guard()
    out.mkdir(parents=True, exist_ok=True)
    write(out / "recovery.csv", rows)
    write(out / "profiles.csv", profiles)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("receipts", "full", "predictions", "evidence", "pilot"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--out", type=Path, default=HERE)
    cli.add_argument("--cached", action="store_true")
    export(**vars(cli.parse_args()))
