"""Equal-slot E9 forecast inputs. Every dynamic feature is observed by the origin."""

import numpy as np

from .dataset import CELLS, CENTER, LABELS, ORIGINS, PAST, PROFILES, ROSTER, SITE, TRAIN

VIEWS = (
    "A",
    "B",
    "C",
    "D",
    "E",
    "F0",
    "F",
    "F2",
    "F4",
    "F8",
    "Fall",
    "Ffar",
    "R0",
    "R",
    "R10",
    "R14",
    "Near",
    "Far",
    "Both",
    "Stale",
    "Power",
    "G3D",
)
# Fixed coordinates: the same layer sees the same field in all nested views.
# Full states use a separate basis but the same input width and parameter count.
WIDTH = TRAIN * (int(ORIGINS[-1]) + 1)
LOCAL, AMP, ANISO, RATE, TRAIL, INNER, OUTER, RINGS = (0, 8, 14, 22, 23, 26, 27, 28)
TIMES = ORIGINS[:, None] + np.arange(1 - PAST, 1)


def standardize(a, *, whole=False):
    """Normalize active entries only. Retain the Euclidean metric of the 3D span."""
    train = a[:TRAIN]
    centered = a - train.mean(axis=(0, 1, 2))
    axes = None if whole else (0, 1, 2)
    scale = np.sqrt(np.mean(centered[:TRAIN] ** 2, axis=axes))
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("Invalid dynamic scale")
    return centered / scale


def inputs(data, name):
    """Return [run, origin, time, feature]. Inactive slots carry standardized zero."""
    if name not in VIEWS:
        raise ValueError("Unknown information set")
    fields = data["rings"]
    x = np.zeros((len(ROSTER), len(ORIGINS), PAST, WIDTH + 2), dtype=np.float32)
    current_only = name in ("A", "B", "D", "E", "F0")
    seen = TIMES[:, -1:] if current_only else TIMES
    assigned = set()

    def put(start, a, *, whole=False):
        stop = start + a.shape[-1]
        if a.ndim != 4 or stop > WIDTH or assigned.intersection(range(start, stop)):
            raise ValueError("Conflicting feature slots")
        assigned.update(range(start, stop))
        x[:, :, -a.shape[2] :, start:stop] = standardize(a, whole=whole)

    def radii(distance, count, lag=0):
        if seen.min() < lag:
            raise ValueError("Missing delayed ring")
        for j, cell in enumerate(CELLS):
            if abs(cell - SITE) in distance:
                slots = fields[:, :, j, :count]
                put(RINGS + j * len(LABELS), slots[:, seen - lag])

    if name == "G3D":
        put(0, data["full"][:, seen], whole=True)
    else:
        profile = fields[..., : len(PROFILES)]
        grad = (profile[:, :, CENTER + 1] - profile[:, :, CENTER - 1]) / (2 * (0.12 / 36))
        put(LOCAL, np.concatenate((profile[:, :, CENTER], grad), axis=-1)[:, seen])
        if name not in ("A", "B", "C", "E"):
            put(AMP, fields[:, :, CENTER, 4:10][:, seen])
        if name not in ("A", "B", "C", "D"):
            put(
                ANISO,
                np.concatenate((fields[:, :, CENTER, 10:14], data["shear"]), axis=-1)[:, seen],
            )
        if name in ("B", "F2", "F4", "F8", "Fall", "Ffar"):
            radius = {"B": 34, "F2": 2, "F4": 4, "F8": 8, "Fall": 34, "Ffar": 10}[name]
            radii(range(6 if name == "Ffar" else 1, radius + 1), len(PROFILES))
        if name in ("R0", "R", "R10", "R14", "Near", "Far", "Both", "Stale", "Power"):
            t = seen[:, -1:] if name == "R0" else seen
            put(RATE, fields[:, :, CENTER, -1:][:, t])
            if name != "R0":
                put(TRAIL, data["past"][:, :, None, :3, 0])
            if name in ("R10", "R14"):
                cell, slot = (10, INNER) if name == "R10" else (14, OUTER)
                put(slot, fields[:, :, cell - 1, 9:10][:, seen])
            if name in ("Near", "Both", "Stale"):
                radii(range(1, 3), len(LABELS))
            if name in ("Far", "Both", "Stale"):
                radii(range(6, 11), len(LABELS), lag=40 if name == "Stale" else 0)
    # Keep typical token norm and geometry amplitude comparable as information is added.
    x[..., :WIDTH] *= np.sqrt(WIDTH / len(assigned))
    # All pilots have the same elongation. Its coefficient cannot be identified here.
    delta = np.array([c.delta for c in ROSTER])
    x[..., WIDTH] = (delta / delta[:TRAIN].std() * np.sqrt(WIDTH / 10))[:, None, None]
    if name == "Power":
        p = np.array([c.power for c in ROSTER])
        x[..., WIDTH + 1] = ((p - p[:TRAIN].mean()) / p[:TRAIN].std() * np.sqrt(WIDTH / 10))[
            :, None, None
        ]
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite inputs")
    return x


def simple(data):
    """Fitted affine scalar controls in physical units. Only pilot data determine slopes."""
    row = data["rings"]
    y = data["target"][:TRAIN, :, :, 0].reshape(-1, 3)
    features = {"flux": row[:, ORIGINS, CENTER, -1:]}
    for cell in (10, 12, 14):
        # Index time separately: NumPy moves advanced indices before separated slices.
        speed = row[:, :, cell - 1, 9][:, ORIGINS]
        features[f"speed{cell}"] = speed
        features[f"carrier{cell}"] = speed * row[:, :, CENTER, 1][:, ORIGINS] / 1e20
    features["delayed10"] = row[:, :, 9, 9][:, ORIGINS - 40]
    for label, obs in features.items():
        x = obs.reshape(len(ROSTER), len(ORIGINS))
        flat = x[:TRAIN].ravel()
        slope = (flat - flat.mean()) @ (y - y.mean(0)) / np.sum((flat - flat.mean()) ** 2)
        intercept = y.mean(0) - flat.mean() * slope
        yield (
            label,
            x[..., None] * slope + intercept,
            {"intercept": intercept.tolist(), "slope": slope.tolist()},
        )
