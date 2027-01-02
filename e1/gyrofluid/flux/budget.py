"""Close the electron k11 budget at each ring and keep real and quadrature projections."""

import re

import numpy as np

from gyrofluid import inputs, start
from gyrofluid.flux import score
from gyrofluid.spatial.score import require

GROUPS = ("x_volume", "x01", "x12", "y", "z_volume", "z")
TERMS = ("drive", "zonal", "product", "stream", "magnetic", "penalty", "drive_delta", "other_delta")
LABELS = [(g, t) for g in GROUPS for t in TERMS] + [
    ("edge", "loss"),
    ("external", "source"),
    ("rhs", "total"),
]
SHAPE = (11, 2, 16, 24, len(LABELS))


def label(i):
    g, t = LABELS[i]
    return {"term": i, "group": g, "component": t}


def harmonic(data):
    """Keep bin, x, z, term. Suppress the DC pedestal before taking the FFT."""
    require(data.shape == SHAPE and np.isfinite(data).all(), "invalid budget array")
    data = data - data[:, :, :, :1, :]
    return np.sqrt(2) * np.fft.rfft(data, axis=3, norm="forward")[:, :, :, 11, :]


def read(lane):
    path = lane.path
    inputs.guard(path)
    code = lane.receipt["exit"]
    sub = lane.req[-1]
    (record,) = re.findall(r"^BUDGET (\d+) (\d+)$", (path / "run.log").read_text(), re.MULTILINE)
    steps, pending = map(int, record)
    require(
        steps == lane.it and pending == (lane.stop["stage"] if code == 3 else 0), "RHS phase count"
    )
    a = np.fromfile(path / "budget.f64", "<f8").reshape(SHAPE)
    used = (steps + sub // 10 - 1) // (sub // 10)
    require(not a[1 + used :].any(), "work beyond accepted steps")
    np.testing.assert_allclose(a[..., :50].sum(-1), a[..., 50], rtol=3.0e-10, atol=2.0e-11)
    # The boundary acts in x0 alone; the prescribed sources have no y dependence.
    require(
        not a[:, 1, :, :, 48].any() and not a[:, 0, :, :, 16:24].any(), "misplaced face or sink"
    )
    require(not np.ptp(a[..., 49], axis=3).any(), "nonzonal source")
    return harmonic(a)


def project(target, h):
    norm = np.vdot(target, target).real
    require(norm > 0, "unresolved projection")
    return target.conj() @ h / norm


def closure(u, v, h):
    """Input modes [2,16], integrated terms [2,16,51]. Last column: sampled full RHS."""
    require(u.shape == v.shape == (2, 16) and h.shape == (2, 16, 51), "closure layout")
    info = {}
    for i in range(2):
        parts = h[i, :, :-1].sum(-1)
        rhs = h[i, :, -1]
        delta = v[i] - u[i]
        for name, a, b in [
            ("parts_full", parts, rhs),
            ("full_delta", rhs, delta),
            ("parts_delta", parts, delta),
        ]:
            info[f"x{i}_{name}_rel"] = score.norm_error(a, b)
    info["closed"] = int(all(e is not None and e <= 1e-6 for e in info.values()))
    return info


def powers(a):
    return np.sum(abs(a) ** 2, axis=1)


def fraction(a):
    p = powers(a)
    require(p.sum() > 0, "empty two-cell signal")
    return p[0] / p.sum()


def partition(a, h):
    """Exact share difference allocation for one subdivision, including all cross terms."""
    b = a + h[..., -1]
    power = np.einsum("xz,xzt->xt", (a + b).conj(), h).real
    s = fraction(a)
    split = ((1 - s) * power[0] - s * power[1]) / powers(b).sum()
    np.testing.assert_allclose(split[-1], fraction(b) - s, atol=1.0e-14)
    return b, split


def improvement(v, n, kinetic, terms, baseline):
    """Additive accounting of paired changes along two actual trajectories."""
    w = 2 * kinetic - v - n
    benefit = (
        np.einsum("xz,xzt->t", w.conj(), terms - baseline).real / np.vdot(kinetic, kinetic).real
    )
    expected = score.norm_error(n, kinetic) ** 2 - score.norm_error(v, kinetic) ** 2
    np.testing.assert_allclose(
        [benefit[-1], benefit[:-1].sum()], expected, rtol=1.0e-6, atol=2.0e-7
    )
    return benefit


def profile(u, v, ref_change, bins):
    """No pressure impulses allowed for a share decomposition."""
    a = u.copy()
    data = []
    split = np.zeros(len(LABELS))
    for j, h in enumerate(bins[1:], 1):
        a, parts = partition(a, h)
        split += parts
        data.append(
            {
                "tenth": j,
                "x0_rms": score.rms(a[0]),
                "x1_rms": score.rms(a[1]),
                "x0_pair_share": fraction(a),
                "share_change": parts[-1],
            }
        )
    np.testing.assert_allclose(
        [split[:-1].sum(), split[-1]], fraction(v) - fraction(u), rtol=1.0e-6, atol=2.0e-7
    )
    ledger = []
    change = bins[1:].sum(0)
    for x in range(2):
        first = project(u[x], bins[0, x]) * start.CS * 1.0e-6
        end = project(v[x], change[x])
        kinetic = project(ref_change[x], change[x])
        for i in range(len(LABELS)):
            ledger.append(
                {"x": x}
                | label(i)
                | {
                    "initial_per_us": first[i].real,
                    "initial_rad_us": first[i].imag,
                    "fluid_re": end[i].real,
                    "fluid_im": end[i].imag,
                    "kinetic_re": kinetic[i].real,
                    "kinetic_im": kinetic[i].imag,
                }
            )
    return ledger, data, split
