"""Independent two-species radial projection for one P1 cell."""

import numpy as np

# Tensor order z,y,x: x is the low bit of each node index.
_edge = (1 + np.sqrt(3) * np.array([[1, -1], [-1, 1]])) / 2
_E = np.kron(_edge, np.kron(_edge, _edge))
_G = np.linalg.inv(_E)


def _q(u):
    n, m, h, p = np.moveaxis(u, -1, 0)
    return h - p - 0.5 * m**2 / n


def _valid(u):
    return (
        np.isfinite(u).all()
        and (u[..., 0] > 0).all()
        and (u[..., 3] > 0).all()
        and (_q(u) > 0).all()
    )


def _beta(b):
    # At a zero endpoint b=1 gives no backoff. Use the last strict dyadic step.
    b = min(b, 1 - 2**-42)
    return b * (1 - 0.01 * (1 - b))


def _fraction(anchor, line):
    """First P or Q zero along the segment from anchor to line."""
    b = 1.0
    for start, end in zip(anchor, line):
        if end[3] <= 0:
            b = min(b, start[3] / (start[3] - end[3]))
        q0, q1 = _q(start), _q(end)
        if q1 <= 0:
            # Q(t) = q0 - d*t - a*t². Avoid cancellation for either sign of d.
            a = 0.5 * (end[1] - start[1]) ** 2 / start[0]
            d = q0 - q1 - a
            disc = np.hypot(d, 2 * np.sqrt(a) * np.sqrt(q0))
            root = 2 * q0 / (disc + d) if d >= 0 else (disc - d) / (2 * a)
            b = min(b, root)
    return b


def _pair(pair, w):
    density = pair[:, :, 0]
    c = density.min(axis=0)
    if c.min() <= 0:
        mean = np.average(c, weights=w)
        if mean <= 0:
            raise ValueError("no positive charge-preserving density")
        density += (1 - _beta(mean / (mean - c.min()))) * (mean - c)
        if not (density > 0).all():
            raise ValueError("density repair lost positivity")

    for line in pair:
        if _valid(line):
            continue
        totals = w @ line
        if not _valid(totals):
            raise ValueError("inadmissible radial totals")
        reserve = w @ _q(line)
        n = line[:, 0]
        if (line[:, 3] > 0).all() and reserve > 0:
            anchor = line.copy()
            anchor[:, 2] = line[:, 3] + 0.5 * line[:, 1] ** 2 / n + n * reserve / totals[0]
        else:
            anchor = n[:, None] * (totals / totals[0])
        if not _valid(anchor):
            raise ValueError("inadmissible radial anchor")
        line += (1 - _beta(_fraction(anchor, line))) * (anchor - line)


@np.errstate(over="raise", invalid="raise", divide="raise")
def project(raw, j, *, vertices=True):
    """Return projected Gauss [species, x+2y+4z, (n,m,H,P)] or raise ValueError."""
    raw = np.asarray(raw, dtype=float)
    j = np.asarray(j, dtype=float)
    if raw.shape != (2, 8, 4) or not np.isfinite(raw).all() or (raw[..., 0] <= 0).any():
        raise ValueError("expected finite Gauss moments with positive density")
    if (
        j.shape != (8,)
        or not np.isfinite(j).all()
        or (j <= 0).any()
        or not np.array_equal(j, j[np.arange(8) ^ 2])
    ):
        raise ValueError("expected positive y-independent Gauss weights")
    try:
        w = _G.T @ j if vertices else j
        if not (w > 0).all():
            raise ValueError("nonpositive effective weight")
        before = _E @ raw if vertices else raw
        if _valid(before) and (not vertices or _valid(raw)):
            return raw.copy()
        after = before.copy()
        for i in range(0, 8, 2):
            _pair(after[:, i : i + 2], w[i : i + 2])
        result = raw + _G @ (after - before) if vertices else after
        if not _valid(result) or (vertices and not _valid(_E @ result)):
            raise ValueError("projection lost positivity")
        return result
    except FloatingPointError as exc:
        raise ValueError("nonfinite projection") from exc
