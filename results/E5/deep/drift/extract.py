"""Reduce saved traces and window statistics. Never feed an observed scale back to a model."""

import argparse
from pathlib import Path

import numpy as np
from forecast import exports
from freerun import inputs
from freerun import startup_metrics as sm

from e0 import floor
from e0.physics import EV
from results.E3B.analyze import SITES, write
from results.E5.deep.report.extract import MODELS, records

HERE = Path(__file__).resolve().parent
IX = np.array(list(SITES)) - 1
TI, TE, GI, QI = (sm.METRICS.index(k) for k in ("Ti", "Te", "Gammai", "Qi"))
IT, IG = (sm.TRACE.index(k) for k in ("Ti", "Gammai"))
FACTOR = 1.5 * EV


def relative(pred, target):
    if np.isfinite(pred).all() and np.isfinite(target).all() and abs(target).sum() > 0:
        return abs(pred - target).sum() / abs(target).sum()
    return None


def rescale(b, c, anchor):
    """Use one observed temperature to test shape on the OTHER 33 cells, not as a forecast."""
    keep = sm.INTERIOR != anchor
    if not (b[TI, anchor - 1] > 0 and c[TI, anchor - 1] > 0):
        raise ValueError("Missing anchor")
    gain = b[TI, anchor - 1] / c[TI, anchor - 1]
    return {
        "anchor": anchor,
        "Ti_gkeyll": b[TI, anchor - 1],
        "Ti_forecast": c[TI, anchor - 1],
        "gain": gain,
        "Ti_raw": relative(c[TI, keep], b[TI, keep]),
        "Ti_scaled": relative(gain * c[TI, keep], b[TI, keep]),
    }


def covariance(trace, values):
    """Split Q into mean instantaneous binormal covariance and time covariance of means."""
    x = trace[:, :, [IT, IG]]
    if x.shape != (100, 3, 2) or not np.isfinite(x).all():
        raise ValueError("Incomplete covariance window")
    mu = x.mean(axis=0)
    np.testing.assert_allclose(mu, values[[TI, GI]][:, IX].T, rtol=1e-8)
    total = values[QI, IX]
    temporal = FACTOR * np.prod(x - mu, axis=2).mean(axis=0)
    return np.stack([total, total - temporal, temporal], axis=1)


def intervals(meta, traces, end):
    """Frame 100 onward: consecutive 40 µs bins with identical support across heating powers."""
    for first in range(100, end, 20):
        for i, site in enumerate(SITES):
            out = {**meta, "first": first, "cell": site}
            for name, x in traces.items():
                for field in ("Ti", "Te", "ne", "exb_turb"):
                    v = x[first - 1 : first + 19, i, sm.TRACE.index(field)]
                    if len(v) != 20 or not np.isfinite(v).all():
                        raise ValueError(f"Incomplete paired history: {meta}, {name}, {field}, {first}")
                    out[f"{name}_{field}"] = v.mean()
            yield out


def export(roots, receipts, dest):
    cases = exports.cohort("validation")
    # The report loader verifies ledgers, terminal identities, warm replays and every NPZ.
    streams = [records(p, m, cases, receipts) for p, m in zip(roots, MODELS.values(), strict=True)]
    bins, scales, heat, profiles = [], [], [], []
    initial = {}
    for case, *parts in zip(cases, *streams, strict=True):
        sid = case.sid
        marker, _, _, _, length = inputs.inspect(receipts, case)
        with np.load(receipts / case.prefix / inputs.REFERENCE, allow_pickle=False) as r:
            ref = floor.moment_run(dict(r))
        traces = {}
        for root, (name, model), part in zip(roots, MODELS.items(), parts, strict=True):
            with np.load(
                root / "post/evidence" / model / f"metrics/{sid}.npz", allow_pickle=False
            ) as f:
                z = dict(f)
            if str(z["marker"]) != marker or tuple(z["channels"]) != sm.TRACE:
                raise ValueError("Unmatched run or trace channels")
            for k in ("frame", "time_s", "revision", "tail_B_values", "tail_A_values", "warm_I_values"):
                np.testing.assert_array_equal(z[k], parts[0][k])
            np.testing.assert_array_equal(z["tail_C_values"], part["tail_C_values"])
            np.testing.assert_array_equal(z["frame"], np.arange(length))
            np.testing.assert_allclose(z["time_s"] * 1e6, z["frame"] * 2, atol=0.05, rtol=0)
            (switch,) = np.flatnonzero(z["revision"][1:] != z["revision"][:-1]) + 1
            if switch < 200 or len(z["cold_trace"]) != length - 1:
                raise ValueError("Unmatched ages or early solver change")
            meta = {
                "run": sid,
                "kappa": case.kappa,
                "delta": case.delta,
                "power_MW": case.power,
                "switch_frame": switch,
            }
            shape = (case.kappa, case.delta)
            np.testing.assert_array_equal(initial.setdefault(shape, z["initial"]), z["initial"])
            truth = z["truth_trace"][1:]
            np.testing.assert_array_equal(traces.setdefault("gkeyll", truth), truth)
            traces[name] = z["cold_trace"]
            for window in ("age", "tail", "warm"):
                b, c = (z[f"{window}_{tag}_values"] for tag in "BC")
                row = {**meta, "window": window, "model": name}
                for site in SITES:
                    scales.append({**row, **rescale(b, c, site)})
                # Multiplicative adjustment of all Ti samples at each radius, holding Gamma_i fixed.
                if (b[TI] <= 0).any() or (c[TI] <= 0).any():
                    raise ValueError("Nonpositive mean temperature")
                profiles.append(
                    {
                        **row,
                        "Ti": relative(c[TI], b[TI]),
                        "Te": relative(c[TE], b[TE]),
                        "Qi": relative(c[QI], b[QI]),
                        "Qi_scaled": relative(c[QI] * b[TI] / c[TI], b[QI]),
                    }
                )
                if window == "warm":
                    continue
                block = slice(399, 499) if window == "age" else slice(-100, None)
                base = covariance(truth[block], b)
                pred = covariance(traces[name][block], c)
                if window == "tail":
                    # Independent check of the within-snapshot term from the saved 24-cell E0 cuts.
                    temp, gamma = (ref[k][-100:] for k in ("Ti", "Gammai"))
                    w = ref["weight"]
                    dt, dg = (x - (x * w).sum(-1, keepdims=True) for x in (temp, gamma))
                    np.testing.assert_allclose(
                        FACTOR * floor.average(dt * dg, w), base[:, 1], rtol=1e-6, atol=1e-4
                    )
                for i, site in enumerate(SITES):
                    j = site - 1
                    se = z[f"{window}_B_se"][QI, j]
                    short, drift = z[f"{window}_B_flags"][QI, j]
                    heat.append(
                        {
                            **row,
                            "cell": site,
                            "earlier": z[f"{window}_A_values"][QI, j],
                            "se": None if short else se,
                            "drift": int(drift),
                            "gkeyll": base[i, 0],
                            "g_space": base[i, 1],
                            "g_time": base[i, 2],
                            "forecast": pred[i, 0],
                            "f_space": pred[i, 1],
                            "f_time": pred[i, 2],
                        }
                    )
        end = 900 if case.kappa == 1.2 else 500
        if length < end:
            raise ValueError("Incomplete matched age")
        bins.extend(intervals(meta, traces, end))
    dest.mkdir(exist_ok=True, parents=True)
    for key, rows in (("history", bins), ("scales", scales), ("heat", heat), ("errors", profiles)):
        write(dest / f"{key}.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", nargs=3, type=Path, required=True, metavar=("MSE", "RELATIVE", "DEEP"))
    cli.add_argument("--receipts", type=Path, required=True)
    cli.add_argument("--dest", type=Path, default=HERE)
    args = cli.parse_args()
    export(args.source, args.receipts, args.dest)
