"""Post-hoc E10 control: use one clock window for the entire triangularity scan at each κ."""

import argparse
from pathlib import Path

import numpy as np

from e9.score import write

from .align_check import repeated
from .alignment import spectrum
from .channels import ORIGINAL, check, pairs, read_case, verify


def shared(clocks):
    """Keep the last ≤200 frames that share the same final revision across all powers and δ."""
    out = {}
    for kappa in sorted({c.kappa for c in clocks}):
        rows = [rev for c, (_, _, rev) in clocks.items() if c.kappa == kappa]
        if len({rev[-1] for rev in rows}) != 1:
            raise ValueError("Mixed solver endpoints")
        stop = min(map(len, rows))
        start = max(
            stop - 200, max(int(np.flatnonzero(rev != rev[-1]).max(initial=-1)) + 1 for rev in rows)
        )
        if start >= stop:
            raise ValueError("No shared final revision")
        out[kappa] = slice(start, stop)
    return out


def run(panel, dest):
    check(panel.parent, dest)
    idx, clocks, _ = verify(panel)
    spans = shared(clocks)
    rows = []
    for pair in pairs():
        for c in pair:
            check(panel.parent, dest)
            sl = spans[c.kappa]
            item = read_case(c, idx[c.sid], clocks[c])
            n, v, phi, w = (
                item["ni"][sl, 1],
                item["exb_x"][sl, 1],
                item["moment9"][sl, 8, 1],
                item["weight"][1],
            )
            s = spectrum(n, v, phi, w)
            direct = repeated(n, v, w)
            for k in ("G", "H", "rho"):
                np.testing.assert_allclose(s[k], direct[k], atol=1e-10)
            np.testing.assert_allclose(s["c"][:, 0], direct["low_rho"], atol=1e-10)
            rows.append(
                {
                    "run": c.sid,
                    "panel": "original" if c in ORIGINAL else "new",
                    "kappa": c.kappa,
                    "delta": c.delta,
                    "MW": c.power,
                    "frames": sl.stop - sl.start,
                    **{k: direct[k].mean() for k in ("G", "H", "rho", "low_G", "low_rho")},
                    "Gammai": (item["Gammai"][sl, 1] * w).sum(1).mean() / 1e20,
                    "Fi": (item["thermali"][sl, 1] * w).sum(1).mean() / 1e3,
                }
            )
    write(dest / "scan.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    cli.add_argument("dest", type=Path)
    run(**vars(cli.parse_args()))
