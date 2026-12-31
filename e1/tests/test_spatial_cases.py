"""Independent checks of native P1 packet order, realizability and provenance."""

import hashlib
import json

import numpy as np
import pytest

from gyrofluid.kinetic import panel, readout
from gyrofluid.spatial import cases


def uniform(ny=24):
    chart = np.arange(20 * 36 * 16, dtype=float).reshape(20, 36, 16)
    dg = np.zeros((9, 36, ny, 16, 8))
    dg[..., 0] = np.array([1, 2, -0.5, 0.6, 2, 4, 6, 4, 10])[:, None, None, None]
    return chart, dg


@pytest.mark.parametrize("ny", [24, 48])
def test_packet(ny):
    chart, dg = uniform(ny)
    cell = dg[:, 3, ny - 1, 7]
    cell[:, 1:] = np.arange(1, 64).reshape(9, 7) * 0.001
    buf = cases.packet(chart, dg)
    header = np.frombuffer(buf, "<f8", count=chart.size).reshape(36, 16, 20)
    np.testing.assert_array_equal(header, chart.transpose(1, 2, 0))
    state = np.frombuffer(buf, "<f8", offset=chart.nbytes).reshape(2, 36, 16, ny, 8, 6)
    for node in range(8):
        x, y, z = (1 if node & mask else -1 for mask in (1, 2, 4))
        f = cell @ [1, x, y, z, x * y, x * z, y * z, x * y * z]
        for species in (0, 1):
            n, m, a, b = f[species:8:2]
            u = m / n
            expected = [n, m, (a + b) / 2, b / 2, 3 * a * u - 2 * n * u**3, b * u / 2]
            np.testing.assert_allclose(state[species, 3, 7, ny - 1, node], expected, atol=1e-14)
    dg[8] *= -4
    assert buf == cases.packet(chart, dg)


def test_extrapolation_is_reported_not_clipped():
    chart, dg = uniform()
    dg[6, 0, 0, 0, 2] = 4.0  # Perpendicular energy negative only beyond Gauss, at y=-1.
    assert cases.check(dg) == {
        "mean": 0,
        "gauss": 0,
        "corner": 4,
        "face_x": 0,
        "face_y": 4,
        "face_z": 0,
        "bad_faces": 1,
    }
    data = np.frombuffer(cases.packet(chart, dg), "<f8", offset=chart.nbytes)
    np.testing.assert_array_equal(data[:48].reshape(8, 6)[:, 3], [1, 1, 5, 5, 1, 1, 5, 5])
    dg[6, 0, 0, 0, 2] = 0
    dg[6, 0, 0, 0, 7] = 2.0  # Negative only where all three coordinates extrapolate.
    assert cases.check(dg) == {
        "mean": 0,
        "gauss": 0,
        "corner": 4,
        "face_x": 0,
        "face_y": 0,
        "face_z": 0,
        "bad_faces": 0,
    }


@pytest.mark.parametrize(("channel", "value"), [(1, 0), (4, 0.25), (7, -1)])
def test_reject_bad_mean(channel, value):
    chart, dg = uniform()
    dg[channel, 0, 0, 0, 0] = value
    assert cases.check(dg)["mean"] == 1
    with pytest.raises(ValueError, match="cell mean"):
        cases.packet(chart, dg)


def test_reject_bad_gauss_and_nonfinite():
    chart, dg = uniform()
    dg[2, 12, 0, 15, 3] = 1.0
    counts = cases.check(dg)
    assert counts["mean"] == 0 and counts["gauss"] == 4
    with pytest.raises(ValueError, match="Gauss"):
        cases.packet(chart, dg)
    dg[2, 12, 0, 15, 3] = np.nan
    with pytest.raises(ValueError, match="fields"):
        cases.packet(chart, dg)


@pytest.mark.parametrize(("ny", "arm"), [(24, "base"), (48, "y48")])
def test_authenticated_frames(tmp_path, monkeypatch, ny, arm):
    root = tmp_path / "gf30g"
    packets = root / "post/packets"
    name = f"00194-{arm}"
    (packets / name).mkdir(parents=True)
    (root / "w01").mkdir()

    def write(path, content):
        path.write_bytes(content)
        return hashlib.sha256(content).hexdigest()

    samples = []
    for frame in panel.TAGS:
        record = {"tag": frame, "time_s": frame * 2.01e-6}
        if frame <= 8:
            record["sha256"] = write(packets / name / f"{frame:05}.tar", bytes([frame]))
        samples.append(record)
    runtime = write(packets / "runtime.json", json.dumps({"sha256": panel.PINS}).encode())
    lane = {"complete": True, "resident": True, "samples": samples}
    report = {"runtime": runtime, "lanes": {name: lane}}
    sha = write(packets / "report.json", json.dumps(report).encode())
    (root / "w01/results.json").write_text(
        json.dumps({"objects": {"report.json": {"sha256": sha}}})
    )
    chart, dg = uniform(ny)

    def decode(raw, frame, time, size):
        assert raw == bytes([frame]) and time == frame * 2.01e-6 and size == ny
        return dg

    monkeypatch.setattr(cases.ladder, "verify", lambda root, sid: (chart, None, None, None))
    monkeypatch.setattr(readout, "decode_packet", decode)
    geometry, frames = cases.load(tmp_path, "00194", ny)
    assert geometry is chart and tuple(frames) == tuple(range(9))
    for frame, (time, fields) in frames.items():
        assert time == frame * 2.01e-6 and fields is dg
    (packets / name / "00001.tar").write_bytes(b"changed")
    with pytest.raises(ValueError, match="unverified panel object"):
        cases.load(tmp_path, "00194", ny)
    (root / "w01/HOLD").touch()
    with pytest.raises(RuntimeError, match="Stopped"):
        cases.load(tmp_path, "00194", ny)


def test_reject_other_pilots_and_grids(tmp_path):
    with pytest.raises(ValueError, match="pilot grids"):
        cases.load(tmp_path, "invalid", 24)
    with pytest.raises(ValueError, match="pilot grids"):
        cases.load(tmp_path, "00222", 36)
