"""Illustrate the measured complex overlap with normalized single-axis power marginals."""

import csv
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.buffer import probes, reduce, run
from gyrofluid.ladder.cases import verify
from gyrofluid.spatial.score import mode, norm, require


def measure(root, job, main, dest):
    inputs.guard(root, job, main, dest, Path(__file__).parent)
    _, proof, folder = response.checked(job, {reduce.REV})
    require(proof["exit"] == 1, "different panel")
    with (main / "responses.csv").open() as f:
        checks = [r for r in csv.DictReader(f) if r["frame"] == "3" and r["k"] == "4"]
    out = []
    for r in checks:
        sid = r["run"]
        scale = int(r["factor"])
        sub = int(r["sub"])
        peak = run.TARGET[sid]
        _, (_, times, _), state, _ = verify(root, sid)
        t = times[3]
        require(t * 1e6 == float(r["time_us"]) and r["pass_response"] == "1", "unverified probe")

        def load(arm, scheme, sid=sid, sub=sub, clock=t):
            path = folder / run.name((sid, arm, 0, scheme, sub))
            inputs.guard(path)
            require(response.load(path / "trace.csv")[3]["time_s"] == clock, "unpaired")
            a = np.fromfile(path / "density.f64", "<f8").reshape(-1, 36, 16, 24)
            return a[3].swapaxes(1, 2)

        signed = (load(f"k4_{scale}_plus", "P") - load(f"k4_{scale}_minus", "P")) * 0.5
        cold = mode(load("cold", "B"), 4)
        direct = mode(signed, 4)
        ref = mode(state(3)[0] / 2e19, peak)
        cosine, coherence = probes.overlap(direct, cold)
        np.testing.assert_allclose(
            [norm(direct), norm(cold), cosine, coherence**2],
            [float(r[k]) for k in ("amp", "cold_amp", "cold_cosine", "projected_share")],
            rtol=3e-12,
            atol=1.0e-25,
        )
        power = [abs(x) ** 2 / np.sum(abs(x) ** 2) for x in (direct, cold, ref)]
        for axis, name in enumerate(("x", "z")):
            a, b, c = [p.sum(axis=1 - axis) for p in power]
            np.testing.assert_allclose([a.sum(), b.sum(), c.sum()], 1.0, atol=1.0e-14, rtol=0.0)
            for i in range(len(a)):
                out.append(
                    {
                        "run": sid,
                        "factor": scale,
                        "sub": sub,
                        "frame": 3,
                        "target": peak,
                        "axis": name,
                        "cell": i,
                        "probe_k4": a[i],
                        "cold_k4": b[i],
                        "ref_target": c[i],
                    }
                )
    require(len(out) == 6 * (36 + 16), "missing marginals")
    response.output(dest, {"signature": out})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
