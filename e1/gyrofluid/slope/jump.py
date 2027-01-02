"""Secondary analysis: central y slope rate from the jump of the advected quantity."""

import csv
import hashlib
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response, start
from gyrofluid.flux import origin, pair
from gyrofluid.flux.score import norm_error, rms
from gyrofluid.geometric import chart
from gyrofluid.inner import audit
from gyrofluid.limiter.panel import initial
from gyrofluid.node import waves
from gyrofluid.slope import ledger, reduce, run
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import ratio, require

ANGLE = 2 * np.pi * 11 / 24
F = np.tan(ANGLE / 2) / np.sqrt(3)
SYMBOL = np.exp(1j * ANGLE) - 1
SCALE = np.sqrt(3) * (1 - np.cos(ANGLE)) / start.STEP[1]


def trace_jump(q):
    return ledger.harmonic(np.roll(origin.trace(q, 1, -1), -1, axis=2) - origin.trace(q, 1, 1))


def evaluate(n, phi, geo):
    """Use the same geometry for both sources; no pressure or kinetic flux evaluation."""
    flow = np.cross(geo[:, :, None, :, 3:6], origin.gradient(phi))[..., 1] / geo[:, :, None, :, 0]
    mean = flow.mean(2, keepdims=True)
    l = ledger.LOW
    v = mean[:, :, 0, l]
    np.testing.assert_allclose(v, mean[:, :, 0, l + 2], atol=2.0e-12, rtol=0.0)
    h = ledger.harmonic(n)
    m = (h[..., l] + h[..., l + 2]) / 2
    s = (h[..., l + 2] - h[..., l]) / 2
    b = m + 1j * s / F
    direct = trace_jump(n)
    check = abs(direct - SYMBOL * b).max()
    require(check < 2.0e-12, "incorrect density jump")
    a = SCALE * v * b
    mean_err = abs(a - SCALE * trace_jump(mean * n) / SYMBOL).max()
    require(mean_err < 1.0e-10, "mean velocity slope symbol")
    drive = (flow - mean) * n.mean(2, keepdims=True)
    q = ledger.harmonic(drive)
    d = ledger.symbol((q[..., l] + q[..., l + 2]) / 2, (q[..., l + 2] - q[..., l]) / 2)
    drive_err = abs(d - SCALE * trace_jump(drive) / SYMBOL).max()
    require(drive_err < 1.0e-10, "fluctuating slope symbol")
    return (
        (m, s, v, a),
        d,
        {"jump_error": check, "advection_error": mean_err, "drive_error": drive_err},
    )


def part(u, k, average):
    x = u[k] if k < 2 else pair.split(u)[k - 2]
    return x.mean(-1) if average else x


def compare(tag, state, reference):
    for i, channel in enumerate(("x0", "x1", "common", "opposite")):
        for avg in (0, 1):
            m, s, _, a = (part(v, i, avg) for v in state)
            n, r, _, t = (part(v, i, avg) for v in reference)
            b = m + 1j * s / F
            j = n + 1j * r / F
            c, h, angle = waves.alignment(m, s)
            yield tag | {
                "part": channel,
                "average": avg,
                "even_rms": rms(m),
                "odd_rms": rms(s),
                "ratio": ratio(rms(s), rms(m)),
                "cos": c,
                "coherence": h,
                "odd_deg": angle,
                "jump_rms": rms(SYMBOL * b),
                "defect": ratio(rms(b), rms(m)),
                "jump_rel": norm_error(b, j),
                "mean_rate_rms_us": rms(a) * start.CS * 1e-6,
                "mean_rate_rel": norm_error(a, t),
                "mean_rate_cos": waves.alignment(a, t)[0],
            }


def swaps(tag, state, native):
    for take in range(8):
        m, s, v = [(native if take & (1 << i) else state)[i] for i in range(3)]
        rate = SCALE * v * (m + 1j * s / F)
        for avg in (0, 1):
            a, t = [part(u, 2, avg) for u in (rate, native[-1])]
            c, h, angle = waves.alignment(a, t)
            yield tag | {
                "native_even": int(bool(take & 1)),
                "native_odd": int(bool(take & 2)),
                "native_velocity": int(bool(take & 4)),
                "average": avg,
                "rate_rel": norm_error(a, t),
                "cosine": c,
                "coherence": h,
                "phase_deg": angle,
            }


def measure(root, job, source, dest):
    inputs.guard(root, job, source, dest, Path(__file__).parent)
    plan, _, out = response.checked(job, {reduce.REV})
    files = plan["files"]
    program = "".join(
        v for k, v in sorted(files.items()) if not k.startswith(("input/", "geometry/"))
    )
    require(hashlib.sha256(program.encode()).hexdigest() == reduce.PIN, "wrong solver")
    g, snaps = cases.load(root, "00194", 24)
    raw = cases.packet(g, initial(snaps[4][1], "radial"))
    require(
        hashlib.sha256(raw).hexdigest() == files[str(run.paths(run.STARTS[0])[0])],
        "original packet",
    )
    seed = np.frombuffer(raw, "<f8", offset=36 * 16 * 20 * 8).reshape(2, 36, 16, 24, 8, 6)[
        0, :2, ..., 0
    ]
    geo = chart.nodal(g)[:2]
    with (source / "scores.csv").open() as f:
        paired = {(r["scheme"], int(r["sub"])) for r in csv.DictReader(f) if r["paired"] == "1"}
    require(all(("N", sub) in paired for sub in (1000, 2000)), "both controls required")
    tables = {"jumps": [], "crosses": [], "identity": []}
    for frame in (4, 5):
        n, p = snaps[frame][1][[0, 8], :2].swapaxes(2, 3) @ cases._basis()
        target, _, errors = evaluate(n, p, geo)
        tag = {"frame": frame, "scheme": "kinetic", "sub": 0}
        tables["jumps"].extend(compare(tag, target, target))
        tables["identity"].append(tag | errors | {"initial_mean": None, "initial_drive": None})
        for req in run.PANEL:
            arm, sub = req[3:]
            if (arm, sub) not in paired or (frame == 4 and arm != "N"):
                continue
            tag = {"frame": frame, "scheme": arm, "sub": sub}
            folder = out / run.name(req)
            inputs.guard(folder)
            phi = np.fromfile(
                folder / ("origin.f64" if frame == 4 else "potential.f64"), "<f8"
            ).reshape(36, 16, 24, 8)
            n = (
                seed
                if frame == 4
                else np.fromfile(folder / "final.f64", "<f8").reshape(audit.SHAPE)[0, :2, ..., 0]
            )
            state, d, errors = evaluate(n, phi[:2], geo)
            first = drive = None
            if frame == 4:
                origin_rates = np.fromfile(folder / "slope.f64", "<c16").reshape(ledger.SHAPE)[
                    0, :, :, 1:
                ]
                first = abs(state[-1] - origin_rates[..., 25] - origin_rates[..., 49]).max()
                drive = abs(d - origin_rates[..., 24] - origin_rates[..., 48]).max()
                require(max(first, drive) < 1.0e-10, "initial trace rate")
            tables["identity"].append(
                tag | errors | {"initial_mean": first, "initial_drive": drive}
            )
            tables["jumps"].extend(compare(tag, state, target))
            if arm == "N":
                tables["crosses"].extend(swaps(tag, state, target))
    response.output(dest, tables)


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
