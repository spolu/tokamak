"""Bind four independent restarts to the verified two-microsecond experiment."""

import csv
import hashlib
from pathlib import Path

import numpy as np

from forecast.exports import digest
from gyrofluid import inputs
from gyrofluid.atlas import run
from gyrofluid.geometric import chart
from gyrofluid.ladder.cases import verify
from gyrofluid.limiter import run as limiter
from gyrofluid.positive import score as previous
from gyrofluid.spatial import cases, score

PRIOR = "9b27e325c61b343fe91c92b74847ebea6894963a857e1ddec730710560a205f2"
RESULTS = Path(__file__).resolve().parents[3] / "results/E10/gyrofluid/positive"


def schedule(job, frames, times, replay):
    _sid, _arm, first, last = job
    score.require(
        job in run.PANEL
        and np.array_equal(frames, np.arange(last + 1))
        and len(times) == last + 1
        and abs(replay - times[first]) < 1e-8,
        "wrong origin or grid",
    )
    body = "".join(f"{float(t)!r}\n" for t in (replay, *times[first + 1 :])).encode()
    run.clocks(job, body)
    return body


def prepare(root, prior):
    inputs.guard(root, prior, RESULTS, Path(__file__).parent)
    files, code, folder, jobs = previous.archive(prior)
    score.require(
        code == 0 and digest(RESULTS / "runs.csv") == PRIOR, "not the completed positive experiment"
    )
    with (RESULTS / "runs.csv").open() as f:
        rows = {previous.key(r): r for r in csv.DictReader(f)}
    data = {}
    for sid in ("00194", "00222"):
        base, snaps = cases.load(root, sid, 24)
        _, (frames, clock, _), _, _ = verify(root, sid)
        geometry = f"geometry/{sid}.bin"
        body = chart.packet(base)
        score.require(hashlib.sha256(body).hexdigest() == files[geometry], "geometry changed")
        data[geometry] = body
        for job in run.PANEL:
            if job[0] != sid:
                continue
            _, arm, first, _ = job
            t0, t1 = (snaps[f][0] for f in (first - 1, first))
            key = [sid, 24, first - 1, arm, 4, run.SUB]
            request = key + [t1 - t0]
            score.require(request in jobs, "not the prespecified clock")
            source = folder / limiter.name(request)
            inputs.guard(source)
            proof = score.packet(source, request, files["input/" + limiter.stem(request) + ".bin"])
            row = rows[tuple(map(str, key))]
            expected = int(not (sid == "00222" and arm == "radial"))
            score.require(
                proof["geometry"] == files[geometry]
                and proof["exit"] == 0
                and row["status"] == "complete"
                and int(row["screen_pass"]) == expected
                and int(row["active_pass"]) == expected,
                "unexpected prior disposition",
            )
            state = (source / "final.f64").read_bytes()
            score.require(
                len(state) == run.N * 8 * 8 and np.isfinite(np.frombuffer(state, "<f8")).all(),
                "bad restart",
            )
            field, _, times = run.paths(job)
            data[str(field)] = body[: 36 * 16 * 20 * 8] + state
            data[str(times)] = schedule(job, frames, clock, t1)
    return data
