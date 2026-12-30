"""E5 atlas windows. FP32 field × time × binormal × radial; no held-out observations."""

import ast
import struct

import numpy as np

STEPS = 100
Z = 8
SHAPE = (9, 36, 24, 16)
STRIDE = 497664
OFFSET = 128
FILE_BYTES = OFFSET + 1000 * STRIDE
CLIP_BYTES = STEPS * STRIDE // 16
FIELDS = (
    "elc_M0",
    "ion_M0",
    "elc_M1",
    "ion_M1",
    "elc_M2par",
    "ion_M2par",
    "elc_M2perp",
    "ion_M2perp",
    "phi",
)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate_header(header):
    check(
        len(header) == OFFSET
        and header[:8] == b"\x93NUMPY\x01\x00"
        and struct.unpack("<H", header[8:10]) == (118,),
        "Unexpected .npy payload",
    )
    check(
        ast.literal_eval(header[10:].decode("ascii").strip())
        == {"descr": "<f4", "fortran_order": False, "shape": (1000, *SHAPE)},
        "Prediction layout",
    )


def span(stop):
    """Inclusive bytes for G(stop-99)..G(stop). G1 occupies file row zero."""
    check(type(stop) is int and STEPS <= stop <= 1000, "Invalid stop")
    return OFFSET + (stop - STEPS) * STRIDE, OFFSET + stop * STRIDE - 1


def prediction(body, scales):
    check(len(body) == STEPS * STRIDE, "Truncated prediction")
    z = np.frombuffer(body, dtype="<f4").reshape(STEPS, *SHAPE)[..., Z]
    mean, std = (np.asarray(scales[k], dtype=np.float64) for k in ("mean", "std"))
    check(mean.shape == std.shape == (9,) and np.all(std > 0), "Scale layout")
    return z * std[None, :, None, None] + mean[None, :, None, None]


def reference(m, phi, end, stop):
    """Only verified training cuts. The last 200 archived frames include G(end)."""
    check(520 <= end <= 1047 and stop in (end, min(end, 1000)), "Reference age")
    check(
        m.shape == (200, 8, 36, 24)
        and phi.shape == (200, 36, 24, 3)
        and m.dtype == phi.dtype == np.dtype("<f4"),
        "Reference layout",
    )
    cut = slice(100 + stop - end, 200 + stop - end)
    return np.concatenate((m[cut], phi[cut, None, :, :, 1]), axis=1)


def pack(a):
    check(a.shape == (STEPS, 9, 36, 24) and np.isfinite(a).all(), "Expected 100 finite midplanes")
    values = np.ascontiguousarray(a.transpose(1, 0, 3, 2), dtype="<f4")
    check(np.isfinite(values).all() and values.nbytes == CLIP_BYTES, "FP32 conversion")
    return values.tobytes()


def verify(values, weights, counts, density):
    """Check time, channel and radial alignment against separate unmodified atlas diagnostics."""
    n = values[:, :2, 1:-1, :]
    check(n.shape == (STEPS, 2, 34, 24), "Density shape")
    invalid = (n <= 0).sum(axis=(0, 3))
    np.testing.assert_array_equal(invalid, counts)
    valid = ~invalid.any(axis=0)
    w = np.asarray(weights, dtype=np.float64)
    check(w.shape == (34, 24) and np.all(w > 0), "Weights")
    np.testing.assert_allclose(w.sum(axis=1), 1, rtol=0, atol=1e-12)
    avg = np.mean(np.sum(n[:, 0] * w, axis=-1), axis=0)
    np.testing.assert_allclose(avg[valid], np.asarray(density)[valid], rtol=1e-10, atol=1e-8)
    return int(valid.sum())
