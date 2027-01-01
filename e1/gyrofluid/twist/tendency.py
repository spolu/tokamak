"""One instantaneous operator decomposition on each archived frame-1 sign. No evolution."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response, start
from gyrofluid.buffer import probes, reduce, static
from gyrofluid.buffer import run as source
from gyrofluid.inner import audit
from gyrofluid.ladder.cases import verify
from gyrofluid.spatial.score import mode, norm, require
from gyrofluid.twist import run

NAMES = (
    "total",
    "loss",
    "source",
    *(f"{kind}_{k}" for k in "xyz" for kind in ("electric", "magnetic_stream", "penalty", "jump")),
)
PER_US = start.CS * 1.0e-6


def project(a, derivatives):
    require(
        norm(a) > probes.RESOLVED and derivatives.shape == (len(NAMES), 36, 16), "rate projection"
    )
    dot = (derivatives * np.conj(a)).sum(axis=(1, 2)) / np.vdot(a, a).real
    parts = dict(zip(NAMES, dot, strict=True))
    for key in ("electric", "magnetic_stream", "penalty", "jump"):
        parts[key] = sum(parts[f"{key}_{k}"] for k in "xyz")
    other = sum(parts[key] for key in ("loss", "source", "electric", "magnetic_stream", "penalty"))
    result = {k: float(v.real) for k, v in parts.items()}
    result["phase_rad_us"] = float(parts["total"].imag)
    result["residual"] = float(abs(parts["total"] - other))
    result["relative_rate"] = norm(derivatives[0]) / norm(a)
    result["lower"] = float(np.vdot(a[:, 0], derivatives[0, :, 0]).real / np.vdot(a, a).real)
    result["upper"] = float(np.vdot(a[:, -1], derivatives[0, :, -1]).real / np.vdot(a, a).real)
    require(result["residual"] < 1.0e-4 and abs(parts["source"]) < 1.0e-10, "projected budget")
    return result


def signed(pair, exe, packet, geometry, k):
    rates = []
    for lane in pair:
        inputs.guard(lane.path, exe.parent, packet, geometry)
        require(probes.available(lane, 1), "intervention by frame one")
        saved = lane.path / "handoff.f64"
        data = subprocess.check_output([exe, packet, geometry, saved], timeout=45)
        rhs = np.frombuffer(data, "<f8").reshape(7, len(NAMES), 36, 16, 24)
        require(np.isfinite(rhs).all(), "nonfinite rate")
        rates.append(rhs)
    a = mode((pair[0].density[1] - pair[1].density[1]) * 0.5, k)
    diff = (rates[0] - rates[1]) * 0.5
    diff -= diff[..., :1].copy()
    coeff = np.fft.rfft(diff, axis=-1, norm="forward")[..., k] * PER_US
    out = []
    for arm, r in zip(run.ARMS, coeff, strict=True):
        stats = project(a, r)
        if arm == "C":
            c = stats
        if arm not in ("T", "Z"):
            require(
                abs(stats["magnetic_stream"] - c["magnetic_stream"]) < 1.0e-12,
                "field affected fixed-state streaming",
            )
        if arm not in ("C", "T", "R"):
            require(abs(stats["jump"]) < 1.0e-4, "spurious discontinuity")
        out.append(
            {"scheme": arm, "amp": norm(a)} | stats | {"delta_vs_C": stats["total"] - c["total"]}
        )
    return out


def measure(root, prior, inner, buffer, exe, dest):
    inputs.guard(root, prior, inner, buffer, exe, dest, Path(__file__).parent)
    folder, packet, receipts = reduce.archive(root, prior, inner, buffer)
    rows = []
    with tempfile.TemporaryDirectory() as work:
        cold = Path(work) / "cold.bin"
        geo = Path(work) / "geometry.bin"
        inputs.guard(cold, geo)
        for sid, peak in run.TARGET.items():
            g = verify(root, sid)[0]
            a, b, _ = run.paths((sid, "cold", 0))
            cold.write_bytes(packet[str(a)])
            geo.write_bytes(packet[str(b)])
            for k in (4, peak):
                for f, sub in probes.SETTINGS:
                    lanes = []
                    for sign in ("plus", "minus"):
                        req = (sid, f"k{k}_{f}_{sign}", 0, "P", sub)
                        lane = audit.lane(
                            req,
                            receipts[req],
                            folder,
                            packet,
                            g,
                            clocks=source.clocks,
                            projection=static.check,
                        )
                        lanes.append(lane)
                    require(lanes[0].times == lanes[1].times, "off-clock rate")
                    label = {
                        "run": sid,
                        "k": k,
                        "factor": f,
                        "sub": sub,
                        "frame": 1,
                        "time_us": lanes[0].times[1] * 1.0e6,
                    }
                    rows.extend(label | r for r in signed(lanes, exe, cold, geo, k))
    require(len(rows) == 84, "tendency roster")
    response.output(dest, {"tendency": rows})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
