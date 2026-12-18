import hashlib
import io
import json
from dataclasses import replace

import numpy as np
import pytest

from forecast import data
from forecast.exports import INPUTS, MARKER, PIN, cohort, stage, verify


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def test_roster():
    training, valid, pilot = (set(cohort(k)) for k in ("train32", "validation", "pilot"))
    assert pilot < training and (len(pilot), len(training), len(valid)) == (8, 32, 16)
    assert not {c.group for c in training} & {c.group for c in valid}
    assert {c.group for c in valid} == {"k1.2_absdelta0.15", "k1.8_absdelta0.60"}
    assert all(c.role == "fit" and c.first in (8, 32) for c in training)
    with pytest.raises(ValueError):
        cohort("test")


@pytest.fixture
def case():
    return cohort("pilot")[0]


def example(case):
    a = {
        "fields": ["phi", *list("abcdefgh")],
        "units": ["V"] + ["x"] * 8,
        "frame": list(range(10)),
        "time_s": [t * 2e-6 for t in range(10)],
        "revision": [data.REVISIONS[0]] * 8 + [data.REVISIONS[1]] * 2,
        "controls": {"kappa": case.kappa, "delta": case.delta, "power_MW": case.power},
    }
    labels = [[k, 0, v] for k, v in reversed(list(data.UNITS.items()))]
    b = {k: a[k].copy() for k in ("frame", "time_s", "revision")}
    b.update(fields_component_units=labels, missing=[])
    return a, b


def test_window_gaps_switches_and_clocks(case):
    a, b = example(case)
    frame, _, _ = data.clock(a, b)
    # First target has a different solver revision than its last history frame.
    np.testing.assert_array_equal(data.origins(frame), [7, 8])
    ids = np.r_[frame, 15 + frame]
    np.testing.assert_array_equal(data.origins(ids), [7, 8, 17, 18])
    np.testing.assert_array_equal(data.origins(ids, 2), [7, 17])
    assert not len(data.origins(ids, 3))
    for bad in ([1, 1, 2], [-1, 0, 1], [1.5, 2.5], [0, 2, 1]):
        with pytest.raises(ValueError):
            data.origins(bad)
    for k in ("time_s", "frame", "revision"):
        a, b = example(case)
        b[k][1] = b[k][-1]
        with pytest.raises(ValueError, match="clock mismatch"):
            data.clock(a, b)
    a, b = example(case)
    a["time_s"][2] = b["time_s"][2] = 4.5e-6
    with pytest.raises(ValueError, match="Bad clock"):
        data.clock(a, b)


@pytest.mark.parametrize(
    "failure", ["unit", "component", "absent", "duplicate", "missing", "potential"]
)
def test_strict_channel_matching(case, failure):
    a, b = example(case)
    labels = b["fields_component_units"]
    if failure == "unit":
        labels[0][2] = "eV"
    elif failure == "component":
        labels[0][1] = 1
    elif failure == "absent":
        labels.pop()
    elif failure == "duplicate":
        labels.append(labels[0])
    elif failure == "missing":
        b["missing"].append([labels[0][0], 5])
    else:
        a["units"][0] = "kV"
    with pytest.raises(ValueError):
        data.columns(a, b)


def fixture_files(case):
    a, b = example(case)
    files = {
        "core/index.json": json.dumps(a).encode(),
        "extended/index.json": json.dumps(b).encode(),
    }
    grid = (4, 2, 2)
    for key, n in (("core", 9), ("extended", 8)):
        buf = io.BytesIO()
        x = np.empty((10, n, *grid), dtype="<f4")
        x[:] = -np.arange(1, n + 1)[:, None, None, None]
        np.save(buf, x, allow_pickle=False)
        files[key + "/fields.npy"] = buf.getvalue()
    buf = io.BytesIO()
    geo = {k: np.ones((n, *grid) if n > 1 else grid, dtype="f4") for k, n in data.STATIC.items()}
    np.savez(buf, **geo, x=np.arange(5), y=np.arange(3), z=np.arange(3))
    files["core/geometry.npz"] = buf.getvalue()
    return files


def fake_get(case, files, *, change=None, corrupt=None):
    objs = {
        k: {"bytes": len(v), "etag": '"' + sha(v)[:32] + '"', "sha256": sha(v)}
        for k, v in files.items()
    }
    marker = {
        "schema": 1,
        "id": case.sid,
        "role": case.role,
        "source_manifest": PIN,
        "recipe": "b" * 40,
        "source_sha256": "a" * 64,
        "objects": objs,
    }
    marker.update(change or {})
    calls = []

    def get(key, **kwargs):
        assert key.startswith(case.prefix)
        key = key.removeprefix(case.prefix)
        calls.append(key)
        if key == MARKER:
            assert not kwargs
            raw = json.dumps(marker).encode()
            return {
                "Body": io.BytesIO(raw),
                "ContentLength": len(raw),
                "Metadata": {"sha256": sha(raw)},
            }
        assert kwargs == {"IfMatch": objs[key]["etag"]}
        raw = files[key] if key != corrupt else bytes(len(files[key]))
        return {"Body": io.BytesIO(raw), "ContentLength": len(raw), "ETag": objs[key]["etag"]}

    return get, calls


def test_stage_and_load(case, tmp_path, monkeypatch):
    monkeypatch.setattr(data, "GRID", (4, 2, 2))
    files = fixture_files(case)
    get, calls = fake_get(case, files)
    stage(get, tmp_path, case)
    assert calls == [MARKER, *INPUTS]
    run = data.load(tmp_path, case)
    assert run.geometry.shape == (11, 4, 2, 2)
    assert run.fields.shape == (10, 9, 4, 2, 2)
    np.testing.assert_array_equal(run.fields[0, :, 0, 0, 0], [-8, -7, -6, -5, -4, -3, -2, -1, -1])
    stage(get, tmp_path, case)
    assert calls == [MARKER, *INPUTS, MARKER]
    path = tmp_path / case.prefix / "core/fields.npy"
    path.write_bytes(bytes(path.stat().st_size))
    for fn in (verify, data.load):
        with pytest.raises(ValueError, match="checksum"):
            fn(tmp_path, case)


def test_wrong_role_or_checksum_never_publishes(case, tmp_path):
    files = fixture_files(case)
    get, calls = fake_get(case, files, change={"role": "select"})
    with pytest.raises(ValueError):
        stage(get, tmp_path, replace(case, sid="00008"))
    assert not calls
    with pytest.raises(ValueError):
        stage(get, tmp_path, case)
    assert calls == [MARKER]
    bad = "extended/fields.npy"
    get, _ = fake_get(case, files, corrupt=bad)
    with pytest.raises(ValueError, match="checksum"):
        stage(get, tmp_path, case)
    assert not (tmp_path / case.prefix / bad).exists()
    assert not (tmp_path / case.prefix / MARKER).exists()
    good, calls = fake_get(case, files)
    stage(good, tmp_path, case)
    assert calls == [MARKER, bad]
    get, _ = fake_get(case, files, change={"recipe": "c" * 40})
    with pytest.raises(ValueError, match="changed"):
        stage(get, tmp_path, case)
