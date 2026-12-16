import hashlib
import json
import struct

import msgpack
import numpy as np
import pytest

from e0.manifest import digest
from e0.native import decode, header
from e0.noise import CHANGES, ORIGINS, blocks, check_change, check_frame, perturb
from e0.noise_run import REVISIONS, assemble, deck, launch
from e0.physics import moments


def checkpoint():
    meta = msgpack.packb(
        {
            "frame": 25,
            "time": 50e-6,
            "polyOrder": 1,
            "basisType": "gkhybrid",
            "Git_commit_hash": ORIGINS[25],
        }
    )
    grid = (3, 4, 4, 12, 8)
    lead = struct.pack("<5sQQQ", b"gkyl0", 1, 3, len(meta)) + meta
    lead += struct.pack("<7Q10d3Q", 2, 5, *grid, *([0] * 5), *([1] * 5), 384, np.prod(grid), 2)
    f = np.zeros((*grid, 48), dtype="<f8")
    f[..., 0] = 3.0
    # Deliberately reverse MPI blocks along z, as opposed to a flat array reshape.
    for k in (2, 0):
        part = f[:, :, k : k + 2]
        lead += struct.pack("<11Q", 1, 1, k + 1, 1, 1, 3, 4, k + 2, 12, 8, part.size // 48)
        lead += part.tobytes()
    return lead


def integrate(f):
    v = np.ones((12, 8, 4))
    constant = np.zeros((*f.shape[:3], 8))
    constant[..., 0] = np.sqrt(8)
    return moments(f, v, (1.0, 1.0), constant, constant, 1.0)


@pytest.mark.parametrize("label", ["B", "C"])
def test_restart_mode_and_patch_roundtrip(tmp_path, label):
    raw = checkpoint()
    source = tmp_path / "source"
    source.write_bytes(raw)
    output, parts, relative = perturb(raw, label)
    mode, epsilon = CHANGES[label]
    assert 0 < relative < epsilon
    before, after = (decode(data)[2] for data in (raw, output))
    expected = before.copy()
    for j in range(4):
        expected[1, j, 1:3, :, :, mode] = 3 * epsilon * np.cos(2 * np.pi * (j + 0.5) / 4)
    np.testing.assert_allclose(after, expected, rtol=1e-14, atol=0)
    changed = check_change(before, after, label, integrate)
    assert changed == ([] if label == "C" else ["M1", "M2par"])
    patch = tmp_path / "mode"
    patch.write_bytes(b"".join(data for _, data in parts))
    recipe = {
        "mode": mode,
        "blocks": [(pos, len(data) // 8) for pos, data in parts],
        "patch_sha256": digest(patch),
        "sha256": hashlib.sha256(output).hexdigest(),
    }
    dest = tmp_path / "restart"
    assemble(source, dest, recipe, patch)
    assert dest.read_bytes() == output and source.read_bytes() == raw
    with pytest.raises(FileExistsError):
        assemble(source, dest, recipe, patch)
    patch.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        assemble(source, tmp_path / "other", recipe, patch)
    with pytest.raises(ValueError, match="length"):
        list(blocks(raw[:-8]))


def test_unchanged_control_and_guards(tmp_path):
    source = tmp_path / "in"
    raw = checkpoint()
    source.write_bytes(raw)
    dest = tmp_path / "A"
    assemble(source, dest, {"sha256": digest(source)})
    assert dest.read_bytes() == raw
    assert ORIGINS == REVISIONS and tuple(ORIGINS) == (25, 125, 550)
    h = header(raw)
    with pytest.raises(ValueError, match="checkpoint"):
        check_frame(h, 25, 50e-6, ORIGINS[25], True)  # toy grid, not 00193
    with pytest.raises(ValueError, match="scan input"):
        deck(b"wrong revision")
    zero = np.zeros((1, 48))
    with pytest.raises(ValueError, match="Ineffective"):
        check_change(zero, zero, "C", integrate)


def test_launch_cannot_overwrite_or_extend_case(tmp_path):
    with pytest.raises(ValueError, match="timeout"):
        launch(tmp_path, 25, "A", timeout_s=10801)
    plan = {
        "id": "00193",
        "controls": [1.7, -0.6, 0.5],
        "cases": [{"origin": 25, "branch": "A", "times_s": [50e-6, 52e-6], "revision": REVISIONS[550]}],
    }
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    path = inputs / "plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="revision or clock"):
        launch(tmp_path, 25, "A")
    plan["cases"][0]["revision"] = REVISIONS[25]
    path.write_text(json.dumps(plan))
    existing = tmp_path / "runs" / "25-A"
    existing.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        launch(tmp_path, 25, "A")
    assert not list(existing.iterdir())
