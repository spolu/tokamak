"""No solver launch. Synthetic clocks, GPU records and native-format diagnostic packets."""

import struct
from types import SimpleNamespace

import msgpack
import numpy as np
import pytest

from gyrofluid.kinetic import execute, panel, readout, spectrum, variant


def setup(key):
    sid, arm = key
    ny = 48 if arm == "y48" else 24
    return (
        f"COLD {arm} 1 36 {ny} 16 12 8 {-0.6 if sid == '00194' else 0.6} "
        f"1000000 0 {14 if arm == 'wall' else 13} .003"
    )


@pytest.mark.parametrize("key", panel.PANEL)
def test_adaptive_clock(key):
    assert panel.command(*key) == ["-g", *variant.options(*key)]
    assert panel.library(key[1]) == ("seam" if key[1] == "seam" else "base")
    c = panel.Clock(*key)
    c.event(setup(key))
    assert c.event("Starting main loop ...") == 0
    dt = 4.97e-9
    t = 0.0
    n = 0
    while t < 16.0e-6:
        t += dt
        n += 1
        c.event(f"STEP {n} {t:.17g} {dt:.17g} {dt:.17g} {int(t / 2.0e-6) + 1}")
    c.event(f"COLD_END {n} {t:.17g} 9")
    assert tuple(tag for tag, _ in c.samples) == panel.TAGS
    assert not c.complete()
    c.event(f"Number of update calls {n}")
    c.event(f"Number of forward-Euler calls {3 * n + 7}")
    assert c.complete()
    with pytest.raises(ValueError):
        c.event(f"STEP {n + 1} {t + dt} {dt} {dt} 9")


def test_wrong_lane_and_clock():
    key = ("00194", "base")
    for line in (
        setup(("00222", "base")),
        setup(("00194", "seam")),
        setup(key).replace("1 36", "0 36"),
        setup(key).replace("1000000", "166667"),
    ):
        with pytest.raises(ValueError):
            panel.Clock(*key).event(line)
    with pytest.raises(ValueError):
        panel.command("00194", "shift")
    for line in (
        "COLD_END 1 5e-9 1",
        "STEP 2 5e-9 5e-9 5e-9 1",
        "STEP 1 5e-9 4e-9 4e-9 1",
        "STEP 1 5e-9 5e-9 5e-9 2",
        "STEP 1 NaN 5e-9 5e-9 1",
    ):
        c = panel.Clock(*key)
        c.event(setup(key))
        c.event("Starting main loop ...")
        with pytest.raises(ValueError):
            c.event(line)


def test_device_assignment():
    rows = [
        (str(j), f"GPU-{j:036x}", "NVIDIA H100", "9.0", "80000", "79999", "580.1") for j in range(8)
    ]
    ids = execute.devices(rows)
    lanes = [
        SimpleNamespace(uuid=u, proc=SimpleNamespace(pid=100 + i), seen=False)
        for i, u in enumerate(ids)
    ]
    execute.verify_residents(lanes, [("101", ids[1])])
    assert [l.seen for l in lanes] == [False, True] + [False] * 6
    with pytest.raises(ValueError):
        execute.verify_residents(lanes, [("101", ids[0])])
    for invalid in (
        rows[:7],
        rows[:7] + [rows[0]],
        rows[:7] + [("7", ids[0], *rows[7][2:])],
        rows[:7] + [(*rows[7][:5], "5", "580.1")],
    ):
        with pytest.raises(ValueError):
            execute.devices(invalid)


def synthetic_dg(ny):
    meta = msgpack.packb(
        {
            "time": 0.0,
            "frame": 0,
            "polyOrder": 1,
            "basisType": "serendipity",
            "Git_commit_hash": variant.REV[:12],
        }
    )
    cells = (36, ny, 16)
    h = (
        struct.pack("<5sQQQ", b"gkyl0", 1, 1, len(meta))
        + meta
        + struct.pack("<5Q6d2Q", 2, 3, *cells, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 64, np.prod(cells))
    )
    a = np.zeros((*cells, 8), dtype="<f8")
    a[..., 0] = 1.0
    return h + a.tobytes()


@pytest.mark.parametrize("ny", [24, 48])
def test_native_packets(tmp_path, ny):
    raw = synthetic_dg(ny)
    for name in panel.names(0):
        (tmp_path / name).write_bytes(raw)
    (tmp_path / "tcv-elc_0.gkyl").write_bytes(b"not to be included")
    packet = execute.bundle(tmp_path, 0, ny)
    fields = readout.decode_packet(packet, 0, 0.0, ny)
    assert fields.shape == (9, 36, ny, 16, 8)
    np.testing.assert_array_equal(fields[..., 1:], 0.0)
    with pytest.raises(ValueError):
        readout.decode_packet(packet, 0, 1e-9, ny)
    with pytest.raises(ValueError):
        readout.decode_packet(packet, 1, 0.0, ny)
    with pytest.raises(ValueError):
        readout.decode_packet(packet, 0, 0.0, 72 - ny)
    (tmp_path / panel.names(0)[0]).write_bytes(raw[:120])
    with pytest.raises(ValueError):
        execute.bundle(tmp_path, 0, ny)


def test_terminal_failure_does_not_count_as_reproduction():
    a = np.ones((9, 36, 24, 16))
    a[0, :2] += 0.02 * np.cos(2 * np.pi * 11 * np.arange(24) / 24)[:, None]
    samples = {key: [] for key in panel.PANEL}
    key = ("00194", "base")
    samples[key] = [(tag, i * 1.0e-6, a) for i, tag in enumerate(panel.TAGS)]
    statuses = dict.fromkeys(panel.PANEL, False)
    tables = spectrum.score(samples, success=statuses)
    assert tables["onset"][0]["base_gate"] is None
    assert tables["onset"][0]["complete"] == 0 and tables["onset"][0]["mode"] == 11


def test_collect_one_step_and_failed_lane(tmp_path, monkeypatch):
    # No subprocess or device access. Test collection of a failed trajectory prefix.
    kit = tmp_path / "kit"
    key = ("00194", "seam")
    done = SimpleNamespace(pid=1234, returncode=None)
    done.poll = lambda: done.returncode
    logs = [setup(key), "Starting main loop ...", "STEP 1 5e-9 5e-9 5e-9 1"]

    def launch(cmd, *, stdin, stdout, stderr, cwd, env):
        assert cmd[:2] == [kit / "pilot", "-g"]
        assert env["TCV_ARM"] == "seam" and env["CUDA_VISIBLE_DEVICES"] == "GPU-one"
        assert env["LD_LIBRARY_PATH"].split(":")[0] == str(kit / "seam")
        stdout.write(("\n".join(logs) + "\n").encode())
        return done

    monkeypatch.setattr(execute.subprocess, "Popen", launch)
    job = execute.Trajectory(key, "GPU-one", kit, tmp_path)
    job.seen = True
    monkeypatch.setattr(execute, "bundle", lambda _, tag, ny: str(tag).encode())
    dest = tmp_path / "packets"
    dest.mkdir()

    def save(name, raw):
        assert name.startswith(job.name + "/")
        with (dest / name.split("/")[1]).open("xb") as f:
            f.write(raw)

    job.update(save)
    assert [r["tag"] for r in job.records] == [0]
    with job.log.open("ab") as f:
        f.write(b"STEP 2 1e-8 5e-9 5e-9 1\n")
    done.returncode = 1
    job.update(save)
    receipt = job.receipt(save)
    assert receipt["complete"] is False
    assert [r["tag"] for r in job.records] == [0, 10001]
    f = np.ones((9, 36, 24, 16, 8))
    f[2:4] = 0.0
    monkeypatch.setattr(readout, "decode_packet", lambda *_: f)
    row, series = readout.trajectory(dest, key, receipt, f[..., 0])
    assert row["samples"] == 2 and row["complete"] == 0 and series[-1][1] == 5.0e-9
    with pytest.raises(ValueError, match="wrong initial state"):
        readout.trajectory(dest, key, receipt, 2 * f[..., 0])
    with pytest.raises(ValueError, match="false completion"):
        readout.trajectory(dest, key, receipt | {"complete": True}, f[..., 0])
    (dest / "10001.tar").write_bytes(b"changed")
    with pytest.raises(ValueError, match="unverified"):
        readout.trajectory(dest, key, receipt, f[..., 0])
