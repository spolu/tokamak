"""Four original clean packets, independent replay intervals, then exact E0 clocks."""

import hashlib
from pathlib import Path

import numpy as np

from gyrofluid import inputs
from gyrofluid.geometric import chart
from gyrofluid.inner import run
from gyrofluid.ladder.cases import verify
from gyrofluid.limiter import panel
from gyrofluid.limiter import run as previous
from gyrofluid.positive import score
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import require


def prepare(root, prior):
    inputs.guard(root, prior, Path(__file__).parent)
    files, code, _, jobs = score.archive(prior)
    require(code == 0, "missing prior")
    data = {}
    for sid, arm, tag in run.STARTS:
        inputs.guard(root, prior)
        base, snaps = cases.load(root, sid, 24)
        _, (labels, t, rev), _, _ = verify(root, sid)
        a, dg = snaps[tag]
        b = snaps[tag + 1][0]
        require(
            np.array_equal(labels[:17], np.arange(17)) and len(set(rev[:17])) == 1, "native clocks"
        )
        require([sid, 24, tag, arm, 4, 1000, b - a] in jobs, "prior clock")
        initial = panel.initial(dg, arm)
        require(not any(cases.check(initial).values()), "inadmissible start")
        mat, geo, clock = run.paths((sid, arm, tag))
        state = cases.packet(base, initial)
        old = "input/" + previous.stem((sid, 24, tag, arm)) + ".bin"
        body = chart.packet(base)
        require(
            hashlib.sha256(state).hexdigest() == files[old]
            and hashlib.sha256(body).hexdigest() == files[str(geo)],
            "prior packet",
        )
        data[str(mat)] = state
        require(data.setdefault(str(geo), body) == body, "geometry")
        data[str(clock)] = "".join(f"{float(x)!r}\n" for x in (a, b, *t[tag + 2 : 17])).encode()
        run.clocks((sid, arm, tag), data[str(clock)])
    return data
