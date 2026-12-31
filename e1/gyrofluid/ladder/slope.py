"""Native modal derivative versus centred differences; separate field and charge errors."""

import argparse
import json
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.kinetic import panel, readout
from gyrofluid.ladder import bilinear, cases, field


def factors(m, ny):
    if not 0 < m < ny / 2:
        raise ValueError("need a nonconstant sub-Nyquist mode")
    a = np.pi * m / ny
    # y-odd DG coefficient divided by the cell mean at that mode.
    return {
        "centered": 1j * np.sin(2 * a) / (2 * np.sqrt(3)),
        "fourier": 1j * np.sqrt(3) * (1 / a - 1 / np.tan(a)),
        "continuous": 1j * np.tan(a) / np.sqrt(3),
    }


def mode(q, m):
    return np.fft.rfft(q - q[:, :1], axis=1, norm="forward")[:, m]


def oracle(ref, y):
    """Residual after allowing any single complex multiplier, even with access to truth."""
    y2 = np.vdot(y, y).real
    if not y2:
        return None
    scaled = y * (np.vdot(y, ref) / y2)
    return np.linalg.norm(scaled - ref) / np.linalg.norm(ref)


def compare(ref, y):
    norm = np.linalg.norm
    den = norm(ref)
    if not den > 0:
        raise ValueError("zero target")
    amp = norm(y)
    return {
        "relative_l2": norm(y - ref) / den,
        "ratio": amp / den,
        "cosine": np.vdot(ref, y).real / (amp * den) if amp else None,
    }


def derivative(a, m):
    """Fixed k. Compare to the y-odd slope coefficient, equivalent to Δy ∂y / (2√3)."""
    modes = factors(m, a.shape[1])
    mean = mode(a[..., 0], m)
    odd = mode(a[..., 2], m)
    for name, value in modes.items():
        y = value * mean
        residual = np.square(abs(odd - y))
        yield {
            "rule": name,
            **compare(odd, y),
            "lower_error_share": residual[:, 0].sum() / residual.sum() if residual.sum() else None,
        }


def charge_test(chart, dg, m):
    """At the nominated k only: predict y-odd charge from means, or supply real slopes."""
    delta = dg[1] - dg[0]
    hat = mode(delta, m)
    phi = mode(dg[8], m)
    rules = factors(m, delta.shape[1])
    target = phi[..., 2]
    base = np.zeros_like(hat[..., [0, 1, 2, 4]])
    base[..., 0] = hat[..., 0]
    c = rules["continuous"]
    for name in ("fv", "mean", *rules, "measured_y", "measured_plane"):
        if name == "fv":
            grad = rules["centered"] * mode(field.solve(chart, delta[..., 0]), m)
            predicted = 0 * hat[..., 2]
        else:
            load = base.copy()
            if name in rules:
                load[..., 2] = rules[name] * hat[..., 0]
            if name.startswith("measured"):
                load[..., 2] = hat[..., 2]
            if name == "measured_plane":
                load = hat[..., [0, 1, 2, 4]]
            predicted = load[..., 2]
            phase = np.exp(2j * np.pi * m * np.arange(delta.shape[1]) / delta.shape[1])
            single = 2 * (phase[None, :, None, None] * load[:, None]).real
            grad = c * mode(bilinear.perpendicular(chart, single), m)
        yield {
            "rule": name,
            "charge_y_l2": compare(hat[..., 2], predicted)["relative_l2"],
            "best_scalar_l2": oracle(target, grad),
            **compare(target, grad),
        }


def run(root, packets, report_sha):
    inputs.guard(root, packets, Path(__file__).parent)
    report = json.loads(readout.read_checked(packets / "report.json", report_sha, 2**20))
    runtime = json.loads(readout.read_checked(packets / "runtime.json", report["runtime"], 2**20))
    if runtime["sha256"] != panel.PINS:
        raise ValueError("Gkeyll build")
    slopes, loads, refined_loads = [], [], []
    for sid, k in cases.MODES.items():
        g, *_ = cases.verify(root, sid)
        for arm in ("base", "y48"):
            refined = arm == "y48"
            ny = 48 if refined else 24
            first = (5 if sid == "00194" else 6) if refined else cases.origin(sid, "growth")
            name = sid + "-" + arm
            lane = report["lanes"][name]
            if not lane["complete"] or tuple(r["tag"] for r in lane["samples"]) != panel.TAGS:
                raise ValueError("incomplete diagnostic control")
            for frame in (first, 8):
                m = (22 if frame == first else (3 if sid == "00194" else 7)) if refined else k
                (info,) = [r for r in lane["samples"] if r["tag"] == frame]
                raw = readout.read_checked(
                    packets / name / f"{frame:05}.tar", info["sha256"], 18 * 2**20
                )
                dg = readout.decode_packet(raw, frame, info["time_s"], ny)
                key = {"run": sid, "ny": ny, "frame": frame, "k": m, "us": info["time_s"] * 1.0e6}
                for label, a in (("phi", dg[8]), ("charge", dg[1] - dg[0])):
                    slopes.extend(key | {"field": label} | r for r in derivative(a, m))
                target = refined_loads if refined else loads
                target.extend(key | r for r in charge_test(g, dg, m))
    return {"derivative": slopes, "load": loads, "refined": refined_loads}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("packets", type=Path)
    p.add_argument("report_sha")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    response.output(args.out, run(args.root, args.packets, args.report_sha))
