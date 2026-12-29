"""Independent heat-flux reconstruction, covariance terms and paired block errors."""

import argparse
import json
from pathlib import Path

import numpy as np
from e0.physics import EV, MASS

from forecast import e5_panel, exports
from freerun import fidelity
from freerun import inputs as receipts

from . import heat, inputs, scores

CUTS = "598d3d2f0581aa17c4406ceb7666f05c882dd13a73c43cb3d942b633d8c99cc5"
TERMS = ("advective", "mean_drift", "triple", "grad_B")


def training(root):
    cuts = root / "shaping/cuts"
    cache = root.parents[1] / ".cache"
    location = cache / "e10-channels/panel.json"
    geom = cache / "e10-replica/source/geometry"
    inputs.guard(cuts, location, geom)
    if exports.digest(cuts / "complete.json") != CUTS:
        raise ValueError("Wrong cutout manifest")
    refs = json.loads((cuts / "complete.json").read_bytes())["receipts"]
    paths = json.loads(location.read_bytes())
    for case in e5_panel.training():
        sid = case.sid
        marker = Path(paths[sid]["marker"])
        details = cuts / f"{sid}.json"
        path = cuts / f"{sid}.npz"
        inputs.guard(marker, path, geom)
        if exports.digest(details) != refs[sid]:
            raise ValueError("Changed receipt")
        proof = json.loads(details.read_bytes())
        if (
            proof["case"] != sid
            or exports.digest(marker) != proof["pin"]
            or exports.digest(path) != proof["sha256"]
        ):
            raise ValueError("Mismatched cutout")
        obj = json.loads(marker.read_bytes())["objects"]["core/geometry.npz"]
        gpath = geom / (obj["sha256"] + ".npz")
        exports.verify_file(gpath, obj)
        with np.load(path, allow_pickle=False) as z, np.load(gpath, allow_pickle=False) as geo:
            yield sid, z["m"][:, :, 12:14], z["phi"][:, 12, :, :], dict(geo)


def validation(root):
    _, cfg = inputs.identity(root)
    roster = exports.cohort("validation")
    base, tails = root / "h1/receipts", root / "fig11"
    inputs.guard(base, tails)
    proofs = fidelity.tails(tails, roster)
    for case, marker in zip(roster, cfg["settings"]["validation_markers"], strict=True):
        folder = base / case.prefix
        inputs.guard(folder, tails / case.sid)
        if receipts.inspect(base, case)[0] != marker:
            raise ValueError("Wrong E0 marker")
        record = fidelity.window(base, tails, case, marker, proofs[case.sid])
        f = record.fields
        yield case.sid, f[:, :8, 12:14, :, 8], f[:, 8, 12, :, 7:10], inputs.geometry(folder)


def recover(m, phi, g, periodic):
    n, ni, _, p, _, a, _, b = m.astype(float).transpose(1, 0, 2, 3)
    if (n <= 0).any() or (ni <= 0).any():
        raise ValueError("Cannot evaluate a full two-cell window")
    tp = MASS["ion"] / EV * (a / ni - (p / ni) ** 2)
    tx = MASS["ion"] / (2 * EV) * b / ni
    phi = phi.astype(float)
    by, bz = g["b_i"][1:, 12, :, 8].astype(float)
    jac = g["jacobgeo"][12, :, 8].astype(float)
    mag = g["bmag"][12, :, 7:10].astype(float)
    np.testing.assert_array_equal(np.ptp(mag, axis=0), 0)
    dy = float(g["y"][1] - g["y"][0])
    dz = float(g["z"][9] - g["z"][7])
    v = phi[..., 1]
    diff = np.roll(v, -1, 1) - np.roll(v, 1, 1)
    if not periodic:
        diff[:, 0] = 2 * (v[:, 1] - v[:, 0])
        diff[:, -1] = 2 * (v[:, -1] - v[:, -2])
    exb = (by * (phi[..., 2] - phi[..., 0]) / dz - bz * diff / (2 * dy)) / (jac * mag[:, 1])
    drift = by * (mag[:, 2] - mag[:, 0]) / dz / (jac * mag[:, 1] ** 2)
    weight = jac.copy()
    if not periodic:
        weight[[0, -1]] /= 2
    return n, ni, tp, tx, exb, drift, weight / weight.sum()


def measure(arrays, ids):
    n, ni, tp, tx, v = (a[ids] for a in arrays[:5])
    drift, w = arrays[5:]

    def avg(a):
        return (a @ w).mean(axis=0)

    def dc(a):
        return a - np.expand_dims(avg(a), -1)

    ne = avg(n)
    ti = (tp + 2 * tx) / 3
    dt = avg(ti)[0] - avg(ti)[1]
    dn = ne[0] - ne[1]
    gamma = avg(dc(n[:, 0]) * dc(v))
    ni, tp, tx, ti = (x[:, 0] for x in (ni, tp, tx, ti))
    if dn == 0:
        raise ValueError("Undefined slope")
    unit = EV * 1e-3
    scale = unit * gamma * avg(ti)
    common = unit * gamma * ne[0] * dt / dn
    result = {
        "n": ne[0] / 1e18,
        "T": avg(ti),
        "gamma": gamma / 1e20,
        "drop": dt,
        "common": common,
        "scale": scale,
        "estimate": common - scale / 40,
    }
    flux = ni * (v + drift * tx)
    for label, temp, factor in [("par", tp, 0.5), ("perp", tx, 1.0), ("total", ti, 1.5)]:
        t = factor * unit * dc(temp)
        parts = (
            avg(ni) * avg(t * dc(v)),
            avg(v) * avg(t * dc(ni)),
            avg(t * dc(ni) * dc(v)),
            avg(t * dc(ni * drift * tx)),
        )
        result[label] = avg(t * dc(flux))
        result.update({label + "_" + k: value for k, value in zip(TERMS, parts, strict=True)})
        np.testing.assert_allclose(sum(parts), result[label], atol=1e-10, rtol=0)
    np.testing.assert_allclose(result["total"], result["perp"] + result["par"], atol=1e-10, rtol=0)
    return result


def collect(root, dest):
    inputs.guard(root, dest)
    dest.mkdir(parents=True, exist_ok=True)
    windows = heat.load(root)
    results = []
    for label, source in [("train", training), ("valid", validation)]:
        for i, (sid, m, phi, g) in enumerate(source(root)):
            for periodic in [False, True]:
                values = recover(m, phi, g, periodic)
                for name, offset in [("A", 0), ("B", 100)]:
                    ix = np.arange(offset, offset + 100)
                    obs = measure(values, ix)
                    ref = windows[label + name]
                    if sid != ref.ids[i]:
                        raise ValueError("Run mismatch")
                    if not periodic:
                        np.testing.assert_allclose(
                            [obs[k] for k in ("n", "T", "gamma", "total")],
                            ref.values[i, heat.SEP],
                            rtol=1e-10,
                            atol=1e-10,
                        )
                        np.testing.assert_allclose(
                            obs["estimate"],
                            ref.estimate("outer", 1 / 40)[i],
                            rtol=1e-10,
                            atol=1e-10,
                        )
                    replicas = [measure(values, ix[np.arange(100) // 20 != j]) for j in range(5)]
                    se = {
                        k + "_se": 2 * np.std([r[k] for r in replicas])
                        for k in ("total", "estimate", "drop")
                    }
                    results.append(
                        {"case": sid, "data": label + name, "periodic": int(periodic), **obs, **se}
                    )
    scores.save(dest / "private-channels.csv", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(len(collect(args.root, args.dest)), "reconstructed case-windows")
