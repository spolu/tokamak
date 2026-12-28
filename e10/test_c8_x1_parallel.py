"""No solver: test the all-arm and within-batch barriers under concurrency."""

import threading

import pytest

from e10 import c8_x1_parallel as p


@pytest.mark.parametrize("count", [1, 2, 4, 8])
def test_gate_receipt_precedes_all_live_processes(tmp_path, monkeypatch, count):
    devices = [f"d{i}" for i in range(count)]
    published = set()
    acked = set()
    proof = p.placement(devices)
    keys = p.x.KEYS

    class Store:
        def save(self, name, records):
            assert name == "gate.json" and tuple(records) == keys
            assert len(acked) == 8
            published.add("gate")

        def send(self, path):
            published.add((path.parent.name, path.name))

    def observed(base, batch, timed, assigned):
        for key in batch:
            assert (key, "origin.npz" if timed else "check.npz") in published
        return {key: {"device": assigned[key], "pid": 10 + keys.index(key)} for key in batch}

    def check(folder, key, tag, ref, controls):
        assert len(controls) == keys.index(key) % 4 + 4 * (tag == "origin")
        controls.append(key)
        return {"steps": 0, "key": key, "metrics": {"others": len(controls)}}

    def fake(binary, dest, key, timed, files, ref, controls, publish, guard, note):
        if timed:
            assert "gate" in published and (key, False) in acked
        publish(dest / ("origin.npz" if timed else "check.npz"))
        for peer in p.batches(devices)[keys.index(key) // count]:
            assert (peer, "origin.npz" if timed else "check.npz") in published
        acked.add((key, timed))
        return [{"steps": 0, "key": key, "metrics": {}}] + ([{"steps": 25}] if timed else [])

    monkeypatch.setattr(p.run, "selection", lambda *a: {})
    monkeypatch.setattr(p.run, "branch", fake)
    monkeypatch.setattr(p, "resident", observed)
    monkeypatch.setattr(p.audit, "observation", check)
    refs = dict.fromkeys(p.x.SID)
    plan = {"arms": keys, "solver": p.twins.REVISION, "data": refs}
    rows, receipt = p.panel(
        None, tmp_path, plan, refs, devices, Store(), lambda: None, lambda *a: None
    )
    assert len(acked) == 16 and tuple(rows) == keys
    assert {k: v["device"] for k, v in receipt["origin"].items()} == proof
    receipt["origin"][keys[-1]]["device"] = "foreign"
    with pytest.raises(ValueError, match="placement"):
        p.verify_placement(devices, receipt)


def test_failed_peer_releases_waiters_without_ack(tmp_path, monkeypatch):
    keys = p.x.KEYS
    entered = threading.Event()
    acks = []

    class Store:
        def send(self, path):
            entered.set()

    def fake(binary, dest, key, timed, files, ref, controls, publish, guard, note):
        if key == keys[-1]:
            assert entered.wait(3)
            raise ValueError("File error")
        publish(dest / "origin.npz")
        acks.append(key)

    monkeypatch.setattr(p.run, "branch", fake)
    with pytest.raises((threading.BrokenBarrierError, ValueError)):
        p.batch(
            None,
            tmp_path,
            keys,
            True,
            dict.fromkeys(keys),
            dict.fromkeys(p.x.SID),
            {},
            Store(),
            lambda: None,
            lambda *a: None,
            p.placement(list(range(8))),
        )
    assert not acks


def test_device_check_is_exact(tmp_path, monkeypatch):
    keys = p.x.KEYS[:2]
    assigned = {keys[0]: "d0", keys[1]: "d1"}
    for i, k in enumerate(keys):
        folder = tmp_path / k / "init"
        folder.mkdir(parents=True)
        (folder / "solver.pid").write_text(str(100 + i))
    monkeypatch.setattr(p.subprocess, "check_output", lambda *a, **kw: "101, d1\n100, d0\n")
    assert p.resident(tmp_path, keys, False, assigned)[keys[0]]["pid"] == 100
    monkeypatch.setattr(p.subprocess, "check_output", lambda *a, **kw: "101, d0\n100, d1\n")
    with pytest.raises(ValueError, match="assignment"):
        p.resident(tmp_path, keys, False, assigned)
