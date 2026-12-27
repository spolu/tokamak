"""E10: decompose the lag-one coefficient and test fixed spatial or state-conditioned gates."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from forecast import exports
from forecast.model import rotate

from . import c8
from . import c8_heads as hd
from . import c8_stencil as st
from . import c8_stencil_report as report
from . import c8_study as study
from . import c8_subspace as sub
from .c8 import require

POSITIONS = (18, 68, 118, 168)
RULES = (
    "self",
    "global",
    "rounded",
    "copy",
    "regions",
    "radial",
    "map",
    "reversed",
    "positions",
    "static",
    "latest",
    "two_tokens",
)


def contributions(message, difference, attention, r):
    m, u = message @ r.T, difference @ r.T
    e = np.square(u).sum(1)
    a = attention[1]
    # Sufficient statistics only; y is axis 1 on the patch grid.
    raw = np.stack([np.ones_like(a), a, e, e * a, (u * m).sum(1), np.square(m).sum(1)], axis=-1)
    return raw.reshape(*hd.GRID, -1).sum(axis=1)


def summary(stats):
    n, a, e, ae, um, mm = stats
    require(n > 0 and e > 0 and mm > 0, "Empty gate support")
    return {
        "mean": a / n,
        "weighted": ae / e,
        "older": (um - ae) / e,
        "coefficient": um / e,
        "recovery": um**2 / (mm * e),
    }


def calibration(stats):
    def fit(s):
        require((s[..., 2] > 0).all(), "Unidentified position")
        return s[..., 4] / s[..., 2]

    radial = stats.sum(1)
    regions = np.stack([radial[:6].sum(0), radial[6:].sum(0)])
    return {
        "global": fit(radial.sum(0)),
        "regions": np.repeat(fit(regions), (6, 12))[:, None, None],
        "radial": fit(radial)[:, None, None],
        "map": fit(stats)[:, None, :],
        "reversed": fit(radial)[::-1, None, None],
    }


def repeated_gate(model, args):
    # With identical tokens at all times, attention is a weighted sum of identical V.
    # Therefore pre-rotation Q and K are the same as those in the one-frame model.
    attn = model.blocks[st.LAYER].time
    stored = []
    hook = attn.qkv.register_forward_hook(lambda m, a, y: stored.append(y))
    try:
        c8.shortened(model, args, 1)
    finally:
        hook.remove()
    q, k, _ = (a[..., st.SL].reshape(-1, st.WIDTH).cpu().double() for a in stored[0].chunk(3, -1))
    q1 = rotate(q, attn.cos[1].cpu().double(), attn.sin[1].cpu().double())
    b = (((q1 - q) * k).sum(1) / np.sqrt(st.WIDTH)).sigmoid().numpy()
    return b.reshape(hd.GRID)


def supplement_args(item, pos, scales, device):
    require(pos in POSITIONS, "Gate support")
    return tuple(
        torch.from_numpy(x[None]).to(device)
        for x in (
            scales.fields.apply(item.fields[pos - 7 : pos + 1], 1),
            scales.geometry.apply(item.geometry, 0),
            scales.controls.apply(item.controls, 0),
        )
    )


def pilot(root, model, scales, device, r, check):
    records = []
    for item in st.pilots(root, scales, check):
        pooled = 0
        for pos in hd.POSITIONS:
            check()
            args = st.arguments(item, pos, scales, device)
            qkv, merged = {}, {}
            with hd.hooks(model, qkv, merged):
                model(*args)
            actual, lagged, weights, _, _ = st.messages(
                model.blocks[st.LAYER].time, qkv[st.LAYER], merged[st.LAYER]
            )
            pooled += contributions(actual, lagged[0], weights, r)
        records.append(pooled)
        print(item.case.sid, "gate calibration", flush=True)
    return np.stack(records)


def score(model, args, truth, coeff, statics, projection, check):
    tape = st.capture(model, args)
    a = tape.attention
    gains = {
        "self": 0.0,
        **coeff,
        "rounded": 0.9,
        "copy": 1.0,
        **statics,
        "latest": repeated_gate(model, args),
        "two_tokens": (a[1] / (a[0] + a[1])).reshape(hd.GRID),
    }
    require(set(gains) == set(RULES), "Gate definitions")
    errors, head = [], []
    forecasts = [study.energy(tape.forecast - truth)]
    for name in RULES:
        check()
        factor = np.broadcast_to(gains[name], hd.GRID).reshape(-1, 1)
        substitute = tape.lagged[0] * factor
        y = tape.predict(substitute)
        head.append(np.square((substitute - tape.message) @ projection.T).sum())
        errors.append(study.energy(y - tape.forecast))
        forecasts.append(study.energy(y - truth))
    stats = contributions(tape.message, tape.lagged[0], a, projection)
    return {
        "forecast": np.stack(forecasts),
        "messages": np.array(head),
        "correction": np.stack(errors),
        "stats": stats,
    }


@torch.inference_mode()
def run(root, weights, folder, device):
    out = folder / "gates"

    def check():
        st.guard(root, out)

    check()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    model, scales, markers, files = hd.prepare(root, weights, device)
    params, _ = study.read_fit(folder / "pilot")
    start = time.monotonic()
    r = np.linalg.qr(sub.projection(model, st.HEAD))[1]
    stats = pilot(root, model, scales, device, r, check)
    coeff = calibration(stats.sum(0))
    np.testing.assert_allclose(coeff["global"], params["lag1"][0], rtol=1e-6)
    hd.persist(out, "calibration.npz", stats=stats)
    manifest = {}
    for item, _, _ in hd.histories(root, "heads", scales, markers, files, check):
        require(len(item.frame) == 200, "Expected verified tail")
        x, g, c = supplement_args(item, POSITIONS[0], scales, device)
        empty = torch.zeros_like(x)
        statics = {
            "static": repeated_gate(model, (empty, g, c)),
            "positions": repeated_gate(model, (empty, torch.zeros_like(g), torch.zeros_like(c))),
        }
        for p in POSITIONS:
            check()
            args = supplement_args(item, p, scales, device)
            truth = scales.fields.apply(item.fields[p + 1], 0).astype(float)
            name = f"{item.case.sid}-{p}.npz"
            manifest[name] = hd.persist(
                out, name, **score(model, args, truth, coeff, statics, r, check)
            )
        print(item.case.sid, "gates seconds", round(time.monotonic() - start, 1), flush=True)
    check()
    hd.save(
        out,
        "heads",
        device,
        manifest,
        calibration=exports.digest(out / "calibration.npz"),
        rules=RULES,
    )


def regional(stats, panel):
    radial = stats.sum(axis=1)
    full = radial.sum(0)
    groups = {
        "all": full,
        "closed": radial[:6].sum(0),
        "SOL": radial[6:].sum(0),
        **{str(i): row for i, row in enumerate(radial)},
    }
    return [
        {
            "panel": panel,
            "radial_patch": name,
            **summary(row),
            "difference_energy_share": row[2] / full[2],
            "message_energy_share": row[5] / full[5],
        }
        for name, row in groups.items()
    ]


def reduce(folder):
    out = folder / "gates"
    meta = json.loads((out / "done.json").read_bytes())
    require(
        exports.digest(out / "calibration.npz") == meta["calibration"]
        and tuple(meta["rules"]) == RULES,
        "Wrong gates",
    )
    with np.load(out / "calibration.npz", allow_pickle=False) as rec:
        train = rec["stats"].sum(0)
    params, _ = study.read_fit(folder / "pilot")
    np.testing.assert_allclose(calibration(train)["global"], params["lag1"][0], rtol=1e-6)
    rows = [r for _, _, r in hd.records(out, "heads", POSITIONS)]
    validation = sum(r["stats"] for r in rows)

    def pooled(key):
        return (
            np.stack([r[key] for r in rows])
            .reshape(16, len(POSITIONS), *rows[0][key].shape)
            .mean(1)
        )

    head = report.recovery(pooled("messages"))
    change = report.recovery(report.prior.joint(pooled("correction")))
    forecast = report.prior.joint(pooled("forecast"))
    loss = forecast[:, 1:] / forecast[:, :1] - 1
    table = []
    for i, name in enumerate(RULES):
        table.append(
            {
                "rule": name,
                **report.describe("message", head[:, i]),
                **report.describe("density", change[:, i, 0]),
                **report.describe("joint", change[:, i, -1]),
                **report.describe("density_mse", loss[:, i, 0]),
                **report.describe("joint_mse", loss[:, i, -1]),
            }
        )
    return table, regional(train, "pilot") + regional(validation, "validation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--report", type=Path)
    a = parser.parse_args()
    if a.report is not None:
        values, profile = reduce(a.folder)
        report.prior.dump(a.report, "gates", values)
        report.prior.dump(a.report, "radial", profile)
    else:
        run(a.root, a.weights, a.folder, a.device)
