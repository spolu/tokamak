"""E10-C8-X1: CPU preparation and strict zero-update gates for the matched GPU experiment."""

import hashlib
from pathlib import Path

import numpy as np
from forecast.exports import digest
from freerun import twins

from e0 import noise
from e0.physics import MASS

from . import sep_phase as phase

ARMS = {"ep": ("elc", 1), "em": ("elc", -1), "ip": ("ion", 1), "im": ("ion", -1)}
SID = {"nt": phase.NT, "pt": phase.PT}
KEYS = tuple(s + "-" + a for s in SID for a in ARMS)
PANEL = (slice(4, 8), slice(2, 14))
MODE = 0


def need(ok, what):
    if not ok:
        raise ValueError(what)


def driver(source):
    """Use exactly E3's solver call, add source observations and bound the output loop."""
    previous = twins.deck(source)
    loop = (Path(twins.__file__).parent / "twins_loop.c").read_text()
    need(previous.count(loop) == 1, "Changed E3 driver")
    code = loop
    for a, b in (
        ("!(frame_curr == 900 || frame_curr == 505)", "frame_curr != 505"),
        ("double times[17];", "double times[2];"),
        ("i<=16;", "i<=1;"),
        ("lead<=16;", "lead<=1;"),
        ("++n > 80000", "++n > 4000"),
        (
            "    struct gkyl_gyrokinetic_stat st =",
            "    for (int s=0; s<2; ++s) gkyl_gyrokinetic_app_write_species_source_mom(app, s, t_curr, id);\n    struct gkyl_gyrokinetic_stat st =",
        ),
        (
            '    if (scanf("%d", &ack) != 1 || ack != id) return 39;',
            '    if (scanf("%d", &ack) != 1) return 39;\n    if (lead==0 && ack==0) return 0;\n    if (ack != id) return 39;',
        ),
    ):
        need(code.count(a) == 1, "Output loop changed")
        code = code.replace(a, b)
    return previous.replace(loop, code)


def apply(base, overlay, target, info):
    """Expand a private X0 overlay in a fresh directory, without editing the original."""
    need(
        target.parent.is_dir() and not target.exists() and digest(overlay) == info["sha256"],
        "Overlay",
    )
    raw = bytearray(base.read_bytes())
    shape = (36, 24, 16, 12, 8)
    with np.load(overlay, allow_pickle=False) as rec:
        index, values = rec["indices"], rec["values"]
        need(
            int(rec["mode"]) == MODE
            and hashlib.sha256(raw).hexdigest() == str(rec["source"]) == info["source"]
            and str(rec["result"]) == info["result"]
            and index.dtype == np.dtype("<u4")
            and len(index) == len(values) == info["count"] > 0
            and (np.diff(index.astype(int)) > 0).all()
            and index[-1] < np.prod(shape)
            and np.isfinite(values).all(),
            "Invalid overlay",
        )
    changes = np.full(shape, np.nan)
    changes.ravel()[index] = values
    count = 0
    for _, lo, box in noise.blocks(raw):
        sl = tuple(slice(k, k + n) for k, n in zip(lo, box.shape[:-1], strict=True))
        mask = np.isfinite(changes[sl])
        count += int(mask.sum())
        box[..., MODE][mask] = changes[sl][mask]
    need(
        count == len(index) and hashlib.sha256(raw).hexdigest() == info["result"],
        "Native byte mismatch",
    )
    with target.open("xb") as f:
        f.write(raw)
    target.chmod(0o400)
    need(digest(target) == info["result"], "Native file changed")


def source_moments(folder, sid, index, t):
    source = []
    for sp in ("elc", "ion"):
        f = folder / f"gkeyll_tcv_miller_scan_{sid}-{sp}_source_HamiltonianMoments_{index}.gkyl"
        need(not f.is_symlink() and 0 < f.stat().st_size < 3_000_000, "Source file")
        h, a = twins.decode(f.read_bytes())
        need(
            h.cells == (36, 24, 16)
            and h.components == 24
            and h.meta["basisType"] == "serendipity"
            and h.meta["polyOrder"] == 1
            and h.meta["frame"] == index
            and h.meta["Git_commit_hash"] == twins.REVISION[:12]
            and h.meta["time"] == t,
            "Invalid source diagnostic",
        )
        source.append(a.reshape(36, 24, 16, 3, 8).transpose(3, 0, 1, 2, 4))
    return np.stack(source)


def norm(a):
    return float(np.sqrt(np.sum(np.square(a, dtype=float))))


def relative(x, ref):
    scale = norm(ref)
    need(scale > 0, "Undefined relative comparison")
    return norm(x - ref) / scale


def drift(phi, ref):
    dx, dy = ref["step"]
    vx = (np.roll(phi, 1, 1) - np.roll(phi, -1, 1)) / (2 * dy)
    return ref["factor"] * np.stack((vx, np.gradient(phi, dx, axis=0)))


def face(phi, ref):
    def trace(block, sign):
        return (block[..., [0, 1, 2, 4]] + sign * np.sqrt(3) * block[..., [3, 5, 6, 7]]) / np.sqrt(
            8
        )

    def residual(upper, lower):
        q = np.einsum("xi,xij->xj", upper.reshape(12, 96), ref["projection"]).reshape(12, 24, 4)
        y = lower.copy()
        q[..., :2] -= q[..., :2].mean(1, keepdims=True)
        y[..., :2] -= y[..., :2].mean(1, keepdims=True)
        return relative(q, y)

    upper = trace(phi[:12, :, -1], 1)
    lower = trace(phi[:12, :, 0], -1)
    good = residual(upper, lower)
    opposite = residual(np.roll(upper, 12, axis=1), lower)
    need(good < 1e-6 and good < opposite, "Wrong parallel connection")
    return good, opposite


def source_gate(source, control):
    need(source.shape == (2, 3, 36, 24, 16, 8) and np.isfinite(source).all(), "Source support")
    scores = []
    for i, sp in enumerate(("elc", "ion")):
        a, other = source[i], control[i]
        v0 = (1e6, 1e4)[i]
        n = norm(other[0])
        need(n > 0 and norm(other[2]) > 0, "No source")
        scores.extend(
            (
                relative(a[0], other[0]),
                norm(a[1] - other[1]) / (n * MASS[sp] * v0),
                relative(a[2], other[2]),
            )
        )
    need(max(scores) <= 1e-6, "Changed restart source")
    return max(scores)


def inspect(dg, src, ref):
    need(
        dg.shape == (9, 36, 24, 16, 8)
        and src.shape == (2, 3, 36, 24, 16, 8)
        and np.isfinite(dg).all()
        and np.isfinite(src).all(),
        "Nonfinite or incomplete observation",
    )
    good, other = face(dg[8], ref)
    x = dg[..., 0] / np.sqrt(8)
    minimum = float(x[:2].mean(2).min())
    need(minimum > 0, "Nonpositive mean density")
    return {
        "face": good,
        "opposite": other,
        "minimum_density": minimum,
        "nonpositive": [int((x[j] <= 0).sum()) for j in (0, 1, 6, 7)],
        "source_norm": [[norm(z) for z in a] for a in src],
    }


def gate(key, dg, source, ref, reference_source):
    need(key in KEYS and key[:2] == str(ref["side"]), "Wrong arm")
    sp, sign = ARMS[key[3:]]
    pressure = 6 + int(sp == "ion")
    expected = ref["expected_" + key[3:]]
    x = dg[..., 0] / np.sqrt(8)
    out = inspect(dg, source, ref)
    out["source_difference"] = source_gate(source, reference_source)
    out["expected"] = max(relative(u, t) for u, t in zip(x[:8], expected, strict=True))
    velocity = drift(x[8], ref)
    gradients = np.gradient(x[pressure].mean(1), axis=0)[PANEL]
    for name in ("d0", "d1"):
        initial = ref[name]
        base = np.gradient(initial[pressure].mean(1), axis=0)[PANEL]
        target = sign * 0.05 * base
        err = relative(gradients - base, target)
        other = max(relative(x[j], initial[j]) for j in range(8) if j != pressure)
        phi = relative(x[8], initial[8])
        u = drift(initial[8], ref)
        vx = relative(velocity[0], u[0])
        vy = relative(velocity[1], u[1])
        rms = float(np.sqrt(np.mean((velocity[1] - u[1]).mean(1) ** 2)))
        need(
            max(out["expected"], err, other) <= 1e-6 and max(phi, vx, vy) <= 1e-7 and rms < 0.01,
            "Initialization outside tolerance",
        )
        out[name] = {
            "gradient": err,
            "other": other,
            "phi": phi,
            "vx": vx,
            "vy": vy,
            "mean_y_rms": rms,
        }
    return out
