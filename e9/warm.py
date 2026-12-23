"""One common E3 origin: compare flux, temporal ordering and frozen XL sensitivity."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast.exports import digest
from freerun import fidelity, inputs, radial, setup

from e10.transport import NAME, cases

from .dataset import CELLS, CENTER, LABELS, ORIGINS, SITE, STEPS, TRAIN, guard, load, mean
from .delay import LAGS, detrend
from .faft import EPS, ORIGIN, H, measured, saved
from .score import VALID, pearson, predictions, write


def observations(root):
    info = json.loads((root / "done.json").read_bytes())
    if info["checkpoint"] != [NAME, inputs.endpoints()[NAME]["sha256"]]:
        raise ValueError("Wrong FAFT endpoint")
    names = [c.sid + ".npz" for c in VALID]
    if set(info["files"]) != set(names):
        raise ValueError("Incomplete FAFT panel")
    rows = []
    for key in names:
        if digest(root / key) != info["files"][key]:
            raise ValueError("Changed observations")
        with np.load(root / key, allow_pickle=False) as rec:
            rows.append(dict(rec))
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def matched(data, pred, obs):
    index = ORIGINS.tolist().index(ORIGIN)
    y = data["target"][TRAIN:, index, :, 0]
    np.testing.assert_allclose(y, obs["target"], rtol=1e-10)
    e3 = obs["saved"][None] - y
    rows = []
    for (method, name), forecast in [
        (("E3", NAME), obs["saved"][None]),
        *((key, p[:, :, index, :, 0]) for key, p in pred.items()),
    ]:
        for j, h in enumerate(STEPS):
            e = forecast[..., j] - y[:, j]
            rows.append(
                {
                    "method": method,
                    "view": name,
                    "horizon_us": 2 * h,
                    "cases": len(y),
                    "truth": y[:, j].mean(),
                    "prediction": forecast[..., j].mean(),
                    "rmse": np.sqrt(np.mean(e**2)),
                    "mae": np.mean(abs(e)),
                    "XL_wins": int((np.mean(e3[..., j] ** 2, axis=0) < np.mean(e**2, axis=0)).sum())
                    if method != "E3"
                    else None,
                }
            )
    return rows


def ordering(name, series):
    """Fixed positive delays and their negatives. Only frames inside B, same 60 flux times."""
    anchors = np.arange(20, 80)
    rows = []
    for transform in (None, detrend):
        g = series["turbulent"][:, :, CENTER]
        if transform:
            g = transform(g)
        signs = []
        for field, picks in LAGS.items():
            for cell, delay in picks.items():
                k = delay // 2
                a = series[field][:, :, cell - 1]
                if transform:
                    a = transform(a)
                r = pearson(g[:, anchors], a[:, anchors + k])
                rev = pearson(g[:, anchors], a[:, anchors - k])
                if k > 0:
                    signs.append((r, rev))
                rows.append(order_row(name, transform, field, cell, delay, r, rev))
        r, rev = np.stack(signs).mean(0)
        rows.append(order_row(name, transform, "six_outer", None, None, r, rev))
    return rows


def order_row(name, transform, field, cell, delay, r, rev):
    return {
        "series": name,
        "detrend": bool(transform),
        "field": field,
        "cell": cell,
        "delay_us": delay,
        "runs": len(r),
        "forward": r.mean(),
        "reverse": rev.mean(),
        "difference": np.mean(r - rev),
        "wins": int((r > rev).sum()),
    }


def comparison(root, data, obs):
    """Post-hoc: does the ordering also occur inside XL's own autonomous warm forecasts?"""
    setup.frozen()
    panel = inputs.prepare(root / "h1/receipts")
    scale = panel.scales.fields
    files, _, _ = fidelity.evidence(root / "free2/w01")
    rows = []
    for i, (run, geo) in enumerate(cases(root, panel, "validation")):
        guard(root, Path("results/E9"))
        if run.case != VALID[i]:
            raise ValueError("Changed order")
        z = saved(root, files, run)
        fields = z * scale.std[:, None, None, None] + scale.mean[:, None, None, None]
        np.testing.assert_allclose(
            [measured(fields[:h], geo) for h in STEPS], obs["saved"][i], rtol=1e-10
        )
        p = radial.midplane(fields, geo, CELLS)
        w = p.weight
        n = p.fields[:, 1]
        dn = n - mean(n, w)[..., None]
        dv = p.exb - mean(p.exb, w)[..., None]
        rows.append(
            {
                "turbulent": mean(dn * dv, w) / 1e20,
                "v_rms": np.sqrt(mean(dv**2, w)),
                "ni_rms": np.sqrt(mean(dn**2, w)),
            }
        )
    actual = {k: data["rings"][TRAIN:, ORIGIN + 1 :, :, LABELS.index(k)] for k in rows[0]}
    network = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    return ordering("Gkeyll", actual) + ordering(NAME, network)


def rms(x):
    return np.sqrt(np.mean(x**2, axis=0))


def gate(x, pos):
    amplitude = rms(x)
    return {
        "rms": float(amplitude[pos]),
        "rank": int((amplitude > amplitude[pos]).sum() + 1),
        "fraction": float(amplitude[pos] ** 2 / np.sum(amplitude**2)),
        "mean": float(x[:, pos[0], pos[1]].mean()),
        "all_rms": amplitude.tolist(),
    }


def sensitivity(obs):
    result = {"device_check_max_abs": float(np.max(abs(obs[f"h{H}_value"] - obs["saved"][:, 1])))}
    for j, h in enumerate((1, H)):
        prefix = f"h{h}_"
        phi = obs[prefix + "phi"][:, -1]
        fd = (obs["edit1"][:, j] - obs["edit-1"][:, j]) / (2 * EPS)
        mismatch = rms(phi[:, 10] - fd) / rms(phi[:, 10])
        if mismatch > 0.01:
            raise ValueError("Failed x=10 finite difference")
        spec = obs[prefix + "spectral"]
        random = rms(obs[prefix + "random"][:, :, -1])
        row = {
            "x10_relative_fd": float(mismatch),
            "head_2_9": gate(obs[prefix + "head"], (1, 8)),
            "first_DC": gate(spec[:, 0], (0, 0)),
            "DC_control_rms": rms(spec[:, 1:, 0, 0]).tolist(),
            "phi_newest_rms": rms(phi).tolist(),
            "phi_newest_mean": phi.mean(0).tolist(),
            "phi_positive": (phi > 0).sum(0).tolist(),
            "phase_control_rms_range": np.stack((random.min(0), random.max(0))).tolist(),
        }
        for quantity in ("all_energy", "phi_energy"):
            raw = obs[prefix + quantity]
            share = (raw / raw.sum((1, 2), keepdims=True)).mean(0)
            distance = abs(np.arange(share.shape[-1]) - SITE)
            row[quantity] = {
                "lag": share.sum(1).tolist(),
                "cell": share.sum(0).tolist(),
                "near": float(share[:, distance <= 2].sum()),
                "distant": float(share[:, distance >= 6].sum()),
                "six_to_ten": float(share[:, (distance >= 6) & (distance <= 10)].sum()),
            }
        result[str(2 * h)] = row
    return result


def main(root, cache, dest):
    guard(root, dest)
    data, info = load(cache / "data")
    pred, _ = predictions(data, info, cache / "probes")
    obs = observations(cache / "faft")
    report = sensitivity(obs)
    warm = matched(data, pred, obs)
    delays = comparison(root, data, obs)
    write(dest / "warm.csv", warm)
    write(dest / "warm-direction.csv", delays)
    with (dest / "faft.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("dest", type=Path)
    main(**vars(cli.parse_args()))
