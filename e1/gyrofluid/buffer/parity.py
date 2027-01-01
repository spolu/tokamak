"""Post hoc: ideal half-turn antisymmetry, leaked k4 and refusal line constraints."""

from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.buffer import probes, reduce, run
from gyrofluid.geometric.chart import nodal
from gyrofluid.geometric.reference import HATS
from gyrofluid.inner import audit, dynamics, feasibility, static
from gyrofluid.ladder.cases import verify
from gyrofluid.positive.oracle import positive, primitive
from gyrofluid.spatial.score import norm, ratio, require


def quadratures(pos, neg, probe):
    odd = (pos - neg) / 2
    a, power, _ = dynamics.spectrum(odd)
    even = (odd + np.roll(odd, 12, axis=1)) / 2
    even -= even.mean(axis=1, keepdims=True)
    # Compare amplitudes; a nominal zero harmonic can have an O(eps)
    # error relative to the parent signal, not to the zero harmonic.
    np.testing.assert_allclose(
        np.sqrt((even * even).mean()),
        np.sqrt(power[1::2].sum()),
        rtol=1e-13,
        atol=32 * np.finfo(float).eps * np.sqrt((odd * odd).mean()),
    )
    return a, power, probes.overlap(a[:, 3], probe)[1]


def calculate(pair, drive, k):
    """The signed half-difference has ideal odd y parity for both odd inputs."""
    require(k in (7, 11), "odd target mode")
    a, p, coherence = quadratures(*pair, dynamics.spectrum((drive[0] - drive[1]) / 2)[0][:, 3])
    other = p.copy()
    other[k - 1] = 0
    mismatch = pair[0] - np.roll(pair[1], 12, axis=1)
    return {
        "swap_rms": np.sqrt(np.mean(mismatch * mismatch)),
        "even_k_share": ratio(p[1::2].sum(), p.sum()),
        "leak_share": ratio(other.sum(), p.sum()),
        "dominant_leak": int(np.argmax(other)) + 1 if other.sum() else None,
        "k4_amplitude": norm(a[:, 3]),
        "k4_leak_share": ratio(p[3], other.sum()),
        "k4_projected": coherence**2 if coherence is not None else None,
    }


def margins(raw, jac):
    """All bad raw Gauss sites and all invalid x0 vertex-line totals, including unvisited cells."""
    issues = []
    for s, x, z, y, i in np.argwhere(~positive(raw)):
        u = raw[:, x, z, y]
        j = jac[x, z]
        pair = slice(2 * (i // 2), 2 * (i // 2) + 2)
        n, m, h, p = u[s, pair].T
        q = h - p - m * m / (2 * n)
        room = np.average(q, weights=j[pair])
        vertex = feasibility.witness(u, j, vertices=True, block=2)
        avg = np.average(u[s], axis=0, weights=j)
        issues.append(
            {
                "s": s,
                "x": x,
                "z": z,
                "y": y,
                "node": i,
                "Tpar_eV": primitive(u[s, i])[2] * 100,
                "cell_Tpar_eV": primitive(avg)[2] * 100,
                "pair_mean_Q": room,
                "energy_feasible": int(np.all(n > 0) and np.all(p > 0) and room > 0),
                "vertex_pairs": int(vertex is not None),
                "vertex_cell": int(feasibility.witness(u, j, vertices=True, block=8) is not None),
            }
        )
    edge = static.E @ raw[:, 0]
    w = jac[0] @ HATS
    totals = (edge * w[None, :, None, :, None]).reshape(2, 16, 24, 4, 2, 4).sum(axis=-2)
    bad = []
    for s, z, y, i in np.argwhere(~positive(totals)):
        low = totals[s, z, y, i] / w[z, 2 * i : 2 * i + 2].sum()
        n, m, h, p = low
        bad.append(
            {
                "s": s,
                "x": 0,
                "z": z,
                "y": y,
                "line": i,
                "nonpositive_n": int(n <= 0),
                "nonpositive_P": int(p <= 0),
                "Q": h - p - m * m / (2 * n) if n > 0 else None,
                "Tpar_eV": 100 * primitive(low)[2] if n > 0 else None,
                "cell_ok": int(positive(totals[s, z, y].sum(axis=0))),
            }
        )
    return issues, bad


def measure(root, job, dest):
    inputs.guard(root, job, dest, Path(__file__).parent)
    _, proof, folder = response.checked(job, {reduce.REV})
    require(proof["exit"] == 1, "different panel")
    parity = []
    points = []
    lines = []
    for sid, k in run.TARGET.items():
        g = verify(root, sid)[0]
        for scale, sub in probes.SETTINGS:
            pairs = []
            for mode in (k, 4):
                values = []
                for sign in ("plus", "minus"):
                    req = (sid, f"k{mode}_{scale}_{sign}", 0, "P", sub)
                    path = folder / run.name(req)
                    inputs.guard(path)
                    data = (
                        np.fromfile(path / "density.f64", "<f8")
                        .reshape(4, 36, 16, 24)
                        .swapaxes(2, 3)
                    )
                    values.append(data)
                pairs.append(values)
            for i in range(4):
                state, direct = ([x[i] for x in p] for p in pairs)
                parity.append(
                    {"run": sid, "k": k, "factor": scale, "sub": sub, "frame": i}
                    | calculate(state, direct, k)
                )
        for req in run.MAIN:
            if req[0] != sid:
                continue
            path = folder / run.name(req)
            inputs.guard(path)
            require("PROPOSING 1" in (path / "run.log").read_text(), "not a declined proposal")
            raw = np.fromfile(path / "failure.f64", "<f8").reshape(audit.SHAPE)
            sites, bad = margins(raw, nodal(g)[..., 0])
            points.extend(dynamics.label(req) | v for v in sites)
            lines.extend(dynamics.label(req) | v for v in bad)
    response.output(dest, {"parity": parity, "points": points, "lines": lines})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
