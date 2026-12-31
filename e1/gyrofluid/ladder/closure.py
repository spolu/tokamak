"""Independent single-state test: can the truncated velocity expansion reconstruct higher fluxes?"""

import argparse
from pathlib import Path

import numpy as np

from gyrofluid import response
from gyrofluid.ladder import project


def fields(raw):
    """Normalized raw moments at simultaneous cell means, ordered by p+2j."""
    n, m, r, p, a, b, _, _, _, _, _, _ = raw
    invalid = (n <= 0) | (p <= 0) | (n * r <= m * m)
    if invalid.any():
        return int(invalid.sum()), {}
    u = m / n
    t = r / n - u * u
    h = p / n
    # Hold the first four fields fixed. Replace unresolved coefficients by zero.
    skew = a / n - u**3 - 3 * t * u
    mix = b / n - u * h
    base4 = u**4 + 6 * u * u * t + 3 * t * t
    base21 = (u * u + t) * h
    base02 = 2 * h * h
    base5 = u**5 + 10 * u**3 * t + 15 * u * t * t
    base31 = h * (u**3 + 3 * u * t)
    base12 = 2 * u * h * h
    low = n * np.stack((base4, base21, base02, base5, base31, base12))
    six = low + n * np.stack(
        (
            4 * u * skew,
            2 * u * mix,
            np.zeros_like(u),
            10 * (u * u + t) * skew,
            h * skew + 3 * (u * u + t) * mix,
            4 * h * mix,
        )
    )
    c, d, e = raw[6:9] - six[:3]
    nine = six[3:] + np.stack((5 * u * c, 3 * u * d, u * e))
    return 0, {4: low, 6: six, 9: nine}


def assess(species, frame, raw):
    if raw.shape != (12, 36, 24, 16) or not np.isfinite(raw).all():
        raise ValueError("invalid native moments")
    count, models = fields(raw)
    for k in (4, 6, 9):
        offset = 6 if k <= 6 else 9
        for i in range(offset, 12):
            p, j = project.POWERS[i]
            metrics = {"relative_l2": None, "fluct_l2": None}
            if not count:
                z = raw[i]
                diff = models[k][i - offset] - z
                ctr = lambda x: x - x.mean(axis=1, keepdims=True)
                metrics = {
                    "relative_l2": project.rms(diff) / project.rms(z),
                    "fluct_l2": project.rms(ctr(diff)) / project.rms(ctr(z)),
                }
            yield {
                "species": species,
                "frame": frame,
                "bad_cells": count,
                "moments": k,
                "p": p,
                "j": j,
                **metrics,
            }


def measure(root):
    rows = []

    def record(species, frame, raw):
        rows.extend(assess(species, frame, raw))

    project.measure(root, observe=record)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("noise", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    response.output(args.dest, {"closure": measure(args.noise.absolute())})
