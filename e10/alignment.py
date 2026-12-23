"""E10: accounting identities for turbulent ion flux, on E0 cuts only."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast.exports import digest
from freerun import inputs, setup

from e9.dataset import CENTER, ORIGINS, ROSTER, SITE, TRAIN, guard, load, mean
from e9.outward import MORE, PANEL, native
from e9.score import write

CASES = (*ROSTER, *MORE)
GROUPS = {
    "pilot": slice(0, TRAIN),
    "validation": slice(TRAIN, len(ROSTER)),
    "other_train": slice(len(ROSTER), None),
}
HORIZONS = (1, 5, 10, 25)
OUTPUTS = ("sigma_n", "sigma_v", "rho", "G")
BANDS = ((1, 2), (3, 4, 5), tuple(range(6, 12)), (0, 12))
MULT = np.array([1.0, *([2.0] * 11), 1.0])


def check(root, out):
    guard(root, out)
    guard(Path("e10"), Path("results/E10/alignment"))


def normalize(x, w):
    fluct = x - mean(x, w)[..., None]
    rms = np.sqrt(mean(fluct**2, w))
    if not np.all(rms > 0):
        raise ValueError("Undefined RMS")
    return rms, fluct / rms[..., None]


def modes(z, w):
    return np.fft.rfft(z * np.sqrt(w), norm="ortho")


def bands(x):
    return np.stack([x[..., b].sum(-1) for b in BANDS], axis=-1)


def spectrum(n, v, phi, w):
    """Use sqrt(w) for Parseval. Keep a separate physical uniform-y density/potential basis."""
    sn, x = normalize(n, w)
    sv, y = normalize(v, w)
    _, z = normalize(phi, w)
    a, b, p = [modes(q, w) for q in (x, y, z)]
    signed = MULT * a.conj() * b
    rho = mean(x * y, w)
    np.testing.assert_allclose(signed.real.sum(-1), rho, atol=2e-14)
    overlap = abs(signed).sum(-1)
    if not np.all((overlap > 0) & (overlap <= 1 + 1e-12)):
        raise ValueError("Spectral overlap")
    h = sn * sv / 1e20
    uniform = np.full(n.shape[-1], 1 / n.shape[-1])
    nu, phiu = [modes(normalize(q, uniform)[1], uniform) for q in (n, phi)]
    voltage = MULT * nu.conj() * phiu
    # Omit endpoint quadratures (identically zero for two real sequences).
    return {
        "rho": rho,
        "H": h,
        "G": h * rho,
        "S": overlap,
        "alignment": rho / overlap,
        "c": bands(signed.real),
        "q": bands(signed.imag)[..., :3],
        "voltage_c": bands(voltage.real),
        "voltage_q": bands(voltage.imag)[..., :3],
        "spectra": np.concatenate(
            [bands(MULT * abs(q) ** 2) for q in (a, b, p)] + [bands(abs(signed))], axis=-1
        ),
    }


def periodic(n, phi, w, geo):
    """Uniform-y periodic finite difference vs native endpoint and quadrature scheme."""
    j, b = [geo[k][SITE, :, 8].astype(float) for k in ("jacobgeo", "bmag")]
    factor = -geo["b_i"][2, SITE, :, 8].astype(float) / (j * b)
    np.testing.assert_allclose(factor, factor[0], rtol=1e-7)
    dy = float(np.diff(geo["y"])[0])
    per = factor[0] * (np.roll(phi, -1, axis=-1) - np.roll(phi, 1, axis=-1)) / (2 * dy)
    exact = factor * np.gradient(phi, dy, axis=-1)
    sn, x = normalize(n, w)

    def contribution(speed):
        return sn * mean(x * (speed - mean(speed, w)[..., None]), w) / 1e20

    count = phi.shape[-1]
    symbol = 1j * np.sin(2 * np.pi * np.fft.rfftfreq(count)) / dy
    symbol[-1] = 0
    spec = factor[0] * np.fft.rfft(phi) * symbol
    cross = MULT * (np.fft.rfft(n).conj() * spec).real / count**2 / 1e20
    coord = ((n - n.mean(-1, keepdims=True)) * per).mean(-1) / 1e20
    np.testing.assert_allclose(coord, cross.sum(-1), atol=2e-12, rtol=2e-12)
    return {
        "periodic": coord,
        "periodic_w": contribution(per),
        "native_y": contribution(exact),
        "periodic_bands": bands(cross),
    }


def block(n, v, w, origins, h, *, future=True):
    first = origins + (1 if future else 1 - h)
    ix = first[:, None] + np.arange(h)
    if ix.min() < 0 or ix.max() >= len(n):
        raise ValueError("Bad alignment support")
    weights = np.tile(w, h) / h
    sn, x = normalize(n[ix].reshape(len(ix), -1), weights)
    sv, y = normalize(v[ix].reshape(len(ix), -1), weights)
    r = mean(x * y, weights)
    return np.stack([sn, sv, r, sn * sv * r / 1e20], axis=-1)


def sample(base, case):
    ref = base / case.prefix / "reference.npz"
    with np.load(ref, allow_pickle=False) as rec:
        n, phi = rec["moment9"][:, [1, 8], 1, :].astype(float).transpose(1, 0, 2)
        v = rec["exb_x"][:, 1].astype(float)
        w = rec["weight"][1].astype(float)
        if n.shape != (200, 24) or list(rec["ix"]) != [5, 12, 26] or int(rec["iz"]) != 8:
            raise ValueError("Mismatched cut")
    with np.load(base / case.prefix / "core/geometry.npz", allow_pickle=False) as geo:
        row = periodic(n, phi, w, geo)
    row.update(spectrum(n, v, phi, w))
    row["local"] = native(ref)[:, 0, :10]
    row["target"] = np.stack([block(n, v, w, ORIGINS, h) for h in HORIZONS], axis=1)
    row["persist"] = np.stack([block(n, v, w, ORIGINS, h, future=False) for h in HORIZONS], axis=1)
    row["trailing"] = block(n, v, w, ORIGINS, 50, future=False)[:, None]
    np.testing.assert_allclose(row["G"][ORIGINS + 1], row["target"][:, 0, 3], atol=1e-11)
    return row


def cov_share(z, component):
    """Per-run time covariance with z divided by time variance of z."""
    d = z - z.mean(1, keepdims=True)
    return (d * (component - component.mean(1, keepdims=True))).sum(1) / (d * d).sum(1)


def product_shares(a, b):
    ma, mb = [q.mean(1, keepdims=True) for q in (a, b)]
    first = (a - ma) * (b + mb) / 2
    second = (b - mb) * (a + ma) / 2
    np.testing.assert_allclose(first + second, a * b - ma * mb, atol=1e-12)
    return cov_share(a * b, first), cov_share(a * b, second)


def accounting(d):
    g, r, h = d["G"], d["rho"], d["H"]
    stats = {k: d[k].mean(1) for k in ("G", "H", "rho", "S", "alignment", "periodic")}
    stats.update({k + "_sd": d[k].std(1) for k in ("G", "rho", "H", "S", "alignment")})
    stats["H_share"], stats["rho_share"] = product_shares(h, r)
    stats["S_share"], stats["alignment_share"] = product_shares(d["S"], d["alignment"])
    stats["cov_H_rho"] = stats["G"] - stats["H"] * stats["rho"]
    for i, band in enumerate(("low", "mid", "high", "ends")):
        comp = d["c"][..., i]
        stats[band + "_rho"] = comp.mean(1)
        stats[band + "_share"] = cov_share(r, comp)
        stats[band + "_periodic"] = d["periodic_bands"][..., i].mean(1)
    np.testing.assert_allclose(
        sum(stats[k + "_share"] for k in ("low", "mid", "high", "ends")), 1, atol=1e-12
    )
    for name in ("periodic", "periodic_w", "native_y"):
        y = d[name]
        stats[name + "_error"] = abs(y - g).mean(1) / abs(g).mean(1)
        stats[name + "_r"] = cov_share(g, y) * g.std(1) / y.std(1)
    return stats


def physical(d):
    stats = accounting(d)
    rows = []
    contrasts = []
    for panel, cut in GROUPS.items():
        for i in np.arange(len(CASES))[cut]:
            case = CASES[i]
            head = {
                "panel": panel,
                "kappa": case.kappa,
                "delta": case.delta,
                "MW": case.power,
                "run": case.sid,
            }
            rows.append({**head, **{k: v[i] for k, v in stats.items()}})
            if case.delta < 0:
                continue
            (j,) = [
                k
                for k, c in enumerate(CASES)
                if (c.kappa, c.delta, c.power) == (case.kappa, -case.delta, case.power)
            ]

            def diff(key, i=i, j=j):
                return stats[key][i] - stats[key][j]

            via_h = diff("H") * (stats["rho"][i] + stats["rho"][j]) / 2
            via_r = diff("rho") * (stats["H"][i] + stats["H"][j]) / 2
            cov = diff("cov_H_rho")
            np.testing.assert_allclose(via_h + via_r + cov, diff("G"), atol=1e-12)
            contrasts.append(
                {
                    **head,
                    "negative_run": CASES[j].sid,
                    "delta_G": diff("G"),
                    "delta_H": diff("H"),
                    "delta_rho": diff("rho"),
                    "via_H": via_h,
                    "via_rho": via_r,
                    "via_cov": cov,
                }
            )
    return rows, contrasts


def prepare(root, cache, out):
    check(root, out)
    guard(cache, out)
    setup.frozen()
    base = root / "h1/receipts"
    inputs.prepare(base)
    old, info = load(cache)
    if info["panel"] != PANEL or len(CASES) != 48:
        raise ValueError("Wrong cache")
    rows = []
    for case in CASES:
        check(root, out)
        rows.append(sample(base, case))
    d = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    for key in ("target", "persist"):
        ref = old["target" if key == "target" else "past"]
        np.testing.assert_allclose(
            d[key][: len(ROSTER), :, 1:, 3], ref[:, :, :3, 0], rtol=3e-8, atol=1e-8
        )
    rings = old["rings"]
    np.testing.assert_allclose(
        d["local"][: len(ROSTER)], rings[:, :, CENTER, :10], rtol=3e-8, atol=1e-8
    )
    np.testing.assert_allclose(d["G"][: len(ROSTER)], rings[:, :, CENTER, -1], rtol=3e-8, atol=1e-8)
    # Only the 24 full-field records support radial profiles, gaps and shear.
    gaps = rings[..., [11, 13]] - rings[..., [10, 12]]
    d["gaps"] = np.concatenate(
        [gaps[:, :, CENTER], gaps[:, :, CENTER + 1] - gaps[:, :, CENTER - 1]], axis=-1
    )
    d["grad"] = rings[:, :, CENTER + 1, :4] - rings[:, :, CENTER - 1, :4]
    sh = old["shear"][..., :2]
    d["shear"] = np.concatenate([sh, abs(sh[..., 1:])], axis=-1)
    if not all(np.isfinite(v).all() for v in d.values()):
        raise ValueError("Nonfinite signals")
    measured, pairs = physical(d)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (out / "values.npz").open("xb") as f:
        np.savez(f, **d)
    tables = out / "tables"
    tables.mkdir()
    write(tables / "accounting.csv", measured)
    write(tables / "shaping.csv", pairs)
    with (out / "ready.json").open("x") as f:
        json.dump(
            {"cases": [c.sid for c in CASES], "sha256": digest(out / "values.npz"), "panel": PANEL},
            f,
        )
    print("Verified 48 records, 24 shape pairs and all common E9 targets.")


def restore(out):
    verify = json.loads((out / "ready.json").read_bytes())
    if verify != {
        "cases": [c.sid for c in CASES],
        "sha256": digest(out / "values.npz"),
        "panel": PANEL,
    }:
        raise ValueError("Changed observations")
    with np.load(out / "values.npz", allow_pickle=False) as rec:
        return dict(rec)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "out"):
        cli.add_argument(name, type=Path)
    prepare(**vars(cli.parse_args()))
