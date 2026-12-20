"""E3-2b: two unchanged and two antithetic Gkeyll continuations at each shared origin."""

import hashlib
import struct
from pathlib import Path

import numpy as np
from e0 import native, noise, noise_run
from e0.physics import MASS, moments

from forecast.data import FIELDS, GRID
from forecast.exports import cohort, digest

STATES = {"00045": (900, 1.2, -0.15), "00225": (505, 1.8, -0.6)}
BRANCHES = {"d0": 0, "d1": 0, "plus": 1, "minus": -1}
REVISION = "6362e2a19fa52eb7fc095023a14a2939504ecacc"
LEADS = 16
EPSILON = 1e-10


def clocks(sid, row):
    start, kappa, delta = STATES[sid]
    (case,) = (c for c in cohort("validation") if c.sid == sid)
    frames = np.arange(start, start + LEADS + 1)
    times = np.array([row["origin_s"], *row["targets_s"][:LEADS]])
    if (
        (case.kappa, case.delta, case.power) != (kappa, delta, 0.5)
        or row["origin"] != start
        or row["revision"] != REVISION[:12]
        or row["old_origin"] != start + int(sid == "00225")
        or row["observations"] != list(range(start - 3, start + 1))
        or row["targets"][:LEADS] != frames[1:].tolist()
        or times.shape != frames.shape
        or not np.isfinite(times).all()
        or np.any(abs(times - 2e-6 * frames) > 1e-7)
        or np.any(abs(np.diff(times) - 2e-6) > 2e-7)
    ):
        raise ValueError("Unmatched solver origin or targets")
    return times


def options(sid):
    _, kappa, delta = STATES[sid]
    return (
        f"kappa={kappa},delta={delta},energy_srcCORE=500000.0,max_run_time=0,"
        f"sim_name=gkeyll_tcv_miller_scan_{sid}"
    )


def deck(source):
    """Keep the published input physics. Replace only the bounded one-step output loop."""
    previous = noise_run.deck(source)
    if previous.count(noise_run.LOOP) != 1:
        raise ValueError("Changed solver loop")
    loop = Path(__file__).with_name("twins_loop.c").read_text()
    return previous.replace(noise_run.LOOP, loop)


def decode(raw):
    """Reassemble the original DG boxes after E0 checks coverage, overlaps and lengths."""
    h = native.header(raw)
    native.validate(raw, h)
    if h.kind not in (1, 3) or h.dtype != "<f8":
        raise ValueError("Expected native float64 cells")
    shape = (*h.cells, h.components)
    if h.kind == 1:
        a = np.frombuffer(raw, h.dtype, offset=h.offset).reshape(shape)
    else:
        a = np.empty(shape, dtype=h.dtype)
        d = len(h.cells)
        (count,) = struct.unpack_from("<Q", raw, h.offset)
        offset = h.offset + 8
        for _ in range(count):
            box = struct.unpack_from(f"<{2 * d + 1}Q", raw, offset)
            offset += 8 * len(box)
            sl = tuple(slice(box[i] - 1, box[i + d]) for i in range(d))
            size = box[-1] * h.components
            a[sl] = np.frombuffer(raw, h.dtype, size, offset).reshape(a[sl].shape)
            offset += size * 8
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite DG coefficient")
    return h, a


def perturb(raw, sign):
    """E0's mode-4 wave and its negative. Both use the unmodified source, never each other."""
    if sign not in (-1, 1):
        raise ValueError("Expected signed perturbation")
    output = bytearray(raw)
    nx, ny, nz, _, _ = native.header(raw).cells
    total = change = 0.0
    for _, lo, block in noise.blocks(output):
        x, y, z = (np.arange(n) + i for i, n in zip(lo[:3], block.shape[:3], strict=True))
        inside = ((x > 0) & (x < nx - 1))[:, None, None] & ((z > 0) & (z < nz - 1))[None, None, :]
        wave = inside * np.cos(2 * np.pi * (y[None, :, None] + 0.5) / ny)
        total += np.einsum("i,i->", block.ravel(), block.ravel())
        before = block[..., 4].copy()
        np.add(
            before,
            sign * EPSILON * wave[..., None, None] * block[..., 0],
            out=block[..., 4],
            where=inside[..., None, None],
        )
        change += np.sum((block[..., 4] - before) ** 2)
    if not 0 < change <= (1.001 * EPSILON) ** 2 * total or not np.isfinite(total):
        raise ValueError("Bad perturbation norm")
    return output, float(np.sqrt(change / total))


def diagnostics(folder, sid, frame, t):
    channels = []
    for key in (*FIELDS[:-1], "field"):
        path = folder / f"gkeyll_tcv_miller_scan_{sid}-{key}_{frame}.gkyl"
        if path.is_symlink() or not 0 < path.stat().st_size <= 1_000_000:
            raise ValueError("Invalid diagnostic member")
        h, a = decode(path.read_bytes())
        noise.check_frame(h, frame, t, REVISION[:12], False)
        channels.append(a)
    return np.stack(channels)


def members(sid):
    start = STATES[sid][0]
    keys = [
        "jacobgeo",
        "bmag_corn",
        "elc_mapc2p_vel",
        "ion_mapc2p_vel",
        f"elc_{start}",
        f"ion_{start}",
    ]
    keys.extend(
        f"{field}_{i}" for i in range(start, start + LEADS + 1) for field in (*FIELDS[:-1], "field")
    )
    return [f"gkeyll_tcv_miller_scan_{sid}-{k}.gkyl" for k in keys]


def assemble(source, dest, sid, row):
    """Create new, separate workspaces. Check both species against simultaneous native moments."""
    frame = STATES[sid][0]
    times = clocks(sid, row)
    for branch in BRANCHES:
        (dest / branch).mkdir(mode=0o700, parents=True, exist_ok=False)
    stem = f"gkeyll_tcv_miller_scan_{sid}-"
    archive = np.stack([diagnostics(source, sid, frame + i, t) for i, t in enumerate(times)])
    jac, bmag = [
        decode((source / (stem + key + ".gkyl")).read_bytes())[1]
        for key in ("jacobgeo", "bmag_corn")
    ]
    info = {}
    for species in ("elc", "ion"):
        key = f"{stem}{species}_{frame}.gkyl"
        raw = (source / key).read_bytes()
        h, f = decode(raw)
        noise.check_frame(h, frame, times[0], REVISION[:12], True)
        m, vmap = decode((source / (stem + species + "_mapc2p_vel.gkyl")).read_bytes())
        if (m.lower, m.upper) != (h.lower[3:], h.upper[3:]):
            raise ValueError("Velocity-map support")
        dv = tuple(
            np.linspace(a, b, n + 1)[1] - a
            for a, b, n in zip(m.lower, m.upper, m.cells, strict=True)
        )
        fields = moments(f, vmap, dv, bmag, jac, MASS[species])
        errors = {}
        for moment in ("M0", "M1", "M2par", "M2perp"):
            ref = archive[0, FIELDS.index(species + "_" + moment)]
            err = float(np.sqrt(np.sum((ref - fields[moment]) ** 2) / np.sum(ref**2)))
            if not err < 1e-6:
                raise ValueError("Native moment recovery failed: " + moment)
            errors[moment] = err
        copies = {}
        for branch, sign in BRANCHES.items():
            data, rel = perturb(raw, sign) if sign else (raw, 0.0)
            if sign:
                header, after = decode(data)
                if (
                    header != h
                    or not np.array_equal(f[..., :4], after[..., :4])
                    or not np.array_equal(f[..., 5:], after[..., 5:])
                ):
                    raise ValueError("Changed non-target coefficient or metadata")
                del after
            path = dest / branch / key
            with path.open("xb") as out:
                out.write(data)
            path.chmod(0o400)
            sha = hashlib.sha256(data).hexdigest()
            if digest(path) != sha:
                raise ValueError("Checkpoint readback mismatch")
            copies[branch] = {"sha256": sha, "relative_dg_l2": rel}
            del data
        if len({r["sha256"] for r in copies.values()}) != 3 or copies["d0"] != copies["d1"]:
            raise ValueError("Invalid branch pairing")
        info[species] = {"key": key, "copies": copies, "recovery": errors}
        del f, raw
    return archive, info


def metrics(left, right, std):
    """Cell-mean standardized errors, split into the y mean and orthogonal fluctuations."""
    if left.shape != right.shape or left.shape != (9, *GRID) or np.shape(std) != (9,):
        raise ValueError("Unmatched fields")
    d = (left.astype("f8") - right) / np.asarray(std)[:, None, None, None]
    mean = d.mean(axis=2, keepdims=True)

    def per_field(x):
        return np.mean(x * x, axis=(1, 2, 3))

    total = per_field(d)
    profile = per_field(mean)
    fluctuation = per_field(d - mean)
    if not np.isfinite(total).all() or not np.allclose(
        total, profile + fluctuation, atol=0, rtol=1e-12
    ):
        raise ValueError("Invalid mean/fluctuation split")
    return {"mse": total.tolist(), "mean": profile.tolist(), "fluctuation": fluctuation.tolist()}
