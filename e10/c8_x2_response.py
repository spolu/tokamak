"""Frozen X2 adjacent and cumulative phase contrasts. All estimates use actual clocks."""

from dataclasses import dataclass

import numpy as np

from e0.physics import CHARGE, MASS

from . import c8_x1_score as one
from .c8_x1 import need

WINDOWS = {"first": slice(0, 1), "early": slice(1, 4), "middle": slice(4, 8), "late": slice(8, 16)}
MODES = {"pooled": slice(None), "3": slice(0, 1), "4": slice(1, 2), "5": slice(2, 3)}
SIDES = ("nt", "pt")
SPECIES = ("elc", "ion")
NA = "undefined"


def wrap(a):
    return np.angle(np.exp(1j * a))


def divide(a, b):
    return float(a / b) if b else NA


def improve(a, b):
    return 1 - float(a / b) if b else NA


def patch(a):
    need(a.shape[-2:] == (36, 16), "Expected native x,z")
    return a[..., 4:8, 2:14].reshape(*a.shape[:-2], 2, 2, 6, 2).mean((-3, -1))


def wave(frames):
    """Positive signed modes 3, 4 and 5, X1 units, direct native-ring FFT."""
    density = frames[:, :2].mean(1) / 1e19
    z = np.fft.fft(patch(density.swapaxes(-3, -2)), axis=1, norm="ortho")
    return 2 * z[:, 3:6].transpose(0, 2, 3, 1)


def velocity(frames, ref, species):
    """Target-patch electric and species pressure velocities in m/s."""
    i = SPECIES.index(species)
    dx = ref["step"][0]
    f = ref["factor"]
    e = (f * np.gradient(frames[:, 8], dx, axis=1)).mean(2)
    n = frames[:, i].mean(2)
    p = frames[:, i + 6].mean(2) * MASS[species] / 2
    need((n > 0).all(), "Invalid y-mean density")
    drift = f.mean(1) * np.gradient(p, dx, axis=1) / (CHARGE[species] * n)
    return patch(e), patch(drift)


def rotation(z, net):
    return z[1:] * (z[:1] if net else z[:-1]).conj()


def aggregate(w, a, r, e, p, control):
    """Pool unnormalized losses before ratios. No fit, no threshold on endpoints."""
    need(
        w.shape == a.shape == r.shape == e.shape == p.shape == control.shape
        and np.isfinite([w, a, r, e, p, control]).all()
        and (w > 0).all(),
        "Missing or invalid support",
    )

    def mean(z):
        return float(np.average(z, weights=w))

    def rms(z):
        return float(np.degrees(np.sqrt(mean(wrap(z) ** 2))))

    def loss(z):
        return float(np.sum(2 * w * np.sin((a - z) / 2) ** 2))

    zero, electric, rule, reverse = map(loss, (0, e, e + p, e - p))
    residual = wrap(a - e)
    delta = wrap(p)
    rr = rms(r)
    pr = rms(control)
    obs = rms(a)
    drive = rms(p)
    projection = divide(mean(residual * delta), mean(delta**2))
    resolved = obs > 5 * rr and drive > 5 * pr
    return {
        "terms": w.size,
        "weight": float(w.sum()),
        "signed_deg": float(np.degrees(mean(a))),
        "signed_E_deg": float(np.degrees(mean(wrap(e)))),
        "signed_pressure_deg": float(np.degrees(mean(delta))),
        "signed_residual_deg": float(np.degrees(mean(residual))),
        "observed_deg": obs,
        "repeat_deg": rr,
        "electric_deg": rms(e),
        "pressure_deg": drive,
        "pressure_repeat_deg": pr,
        "predicted_deg": rms(e + p),
        "residual_deg": rms(residual),
        "projection": projection,
        "same_sign": int(np.count_nonzero(residual * delta > 0)),
        "pair_cos": mean(np.cos(a)),
        "repeat_cos": mean(np.cos(r)),
        "loss_zero": zero,
        "loss_E": electric,
        "loss_rule": rule,
        "loss_reverse": reverse,
        "gain_vs_zero": improve(rule, zero),
        "gain_vs_E": improve(rule, electric),
        "gain_vs_reverse": improve(rule, reverse),
        "observed_above_repeat": int(obs > 5 * rr),
        "pressure_above_repeat": int(drive > 5 * pr),
        "resolved": int(resolved),
        "amplitude": int(resolved and rule < min(electric, reverse)),
        "direction": int(resolved and rule < reverse and projection != NA and projection > 0),
    }


@dataclass(frozen=True)
class Series:
    waves: np.ndarray
    speed: np.ndarray
    clocks: np.ndarray
    scale: np.ndarray

    @classmethod
    def from_frames(cls, frames, ref, species):
        """Inputs ordered plus, minus, A0, A1. No branch uses another branch's velocity."""
        need(
            len(frames) == 4 and all(f.shape == (17, 9, 36, 24, 16) for f in frames),
            "Trajectory shape",
        )
        z = np.stack([wave(f) for f in frames])
        need(np.isfinite(z).all() and (abs(z) > 0).all(), "Undefined wave phase")
        speeds = np.stack([velocity(f, ref, species) for f in frames])
        speeds[:, 1] *= one.COEF[species]
        k = -2 * np.pi * one.MODES / (24 * ref["step"][1])
        return cls(z, speeds, ref["times"], k)

    def angles(self, kind):
        need(kind in ("step", "net_path", "net_initial"), "Unknown velocity path")
        cp, cm, c0, c1 = (rotation(z, kind != "step") for z in self.waves)
        w = np.sqrt(abs(c0) * abs(c1))
        a = np.angle(cp * cm.conj())
        r = np.angle(c0 * c1.conj())
        f = np.diff(self.clocks)[:, None, None, None] * self.scale

        def integrate(u):
            if kind == "net_initial":
                return u[0, ..., None] * np.cumsum(f, axis=0)
            delta = u[:-1, ..., None] * f
            return delta if kind == "step" else delta.cumsum(0)

        e, p = self.speed[0] - self.speed[1]
        control = self.speed[2, 1] - self.speed[3, 1]
        return w, a, r, integrate(e), integrate(p), integrate(control)


def measure(side, species, frames, ref, frozen):
    series = Series.from_frames(frames, ref, species)
    rows = []
    first = []
    for kind in ("step", "net_initial", "net_path"):
        data = series.angles(kind)
        if kind == "step":
            prediction, original_weight, gap = frozen
            np.testing.assert_allclose(data[4][0], prediction, rtol=1e-8, atol=1e-10)
            for weights, w, r in [("new", data[0][0], data[2][0]), ("X1", original_weight, gap)]:
                for k, sl in MODES.items():
                    stats = one.score(
                        data[1][0, ..., sl], prediction[..., sl], w[..., sl], r[..., sl]
                    )
                    first.append(
                        {"side": side, "species": species, "weights": weights, "mode": k, **stats}
                    )
        spans = {f"j{i + 1:02}": slice(i, i + 1) for i in range(16)}
        if kind == "step":
            spans.update(WINDOWS)
        for window, time in spans.items():
            for mode, sl in MODES.items():
                stats = aggregate(*(z[time, ..., sl] for z in data))
                rows.append(
                    {
                        "side": side,
                        "species": species,
                        "kind": kind,
                        "window": window,
                        "mode": mode,
                        "from_us": 0 if kind != "step" else time.start * 2,
                        "through_us": time.stop * 2,
                        **stats,
                    }
                )
    return rows, first


def decisions(rows):
    result = {}
    for sp in SPECIES:
        q = [
            r for r in rows if r["species"] == sp and r["mode"] == "pooled" and r["kind"] == "step"
        ]
        result[sp] = {}
        for group in WINDOWS:
            g = [r for r in q if r["window"] == group]
            need(len(g) == 2 and {r["side"] for r in g} == set(SIDES), "Incomplete decision")
            result[sp][group] = {
                k: all(r[k] for r in g) for k in ("resolved", "amplitude", "direction")
            }
        result[sp]["delayed_recovery"] = (
            result[sp]["late"]["amplitude"] and not result[sp]["first"]["amplitude"]
        )
    return result
