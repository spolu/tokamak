"""Exercise the local watchdog without SSH, cloud API access or GPU allocation."""

import json
import subprocess
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def controller(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import scw_h100

    monkeypatch.setattr(scw_h100, "MIRROR", tmp_path)
    monkeypatch.setattr(
        scw_h100, "subprocess", SimpleNamespace(SubprocessError=subprocess.SubprocessError)
    )
    return scw_h100


def test_release_only_detaches_owned_ip_after_gpu_stops(controller, monkeypatch):
    s = {"state": "running", "protected": False, "public_ips": [{"id": "ip", "tags": [controller.TAG]}]}
    calls = []

    def scw(resource, action, *args):
        calls.append((resource, action))
        if action == "stop":
            assert "--wait" in args
            s["state"] = "stopped"
        if action == "detach":
            assert s["state"] == "stopped"
            s["public_ips"] = []
        if action == "get":
            return {"ip": {"tags": [controller.TAG], "server": None}}
        if action == "update":
            assert "protected=true" in args
            s["protected"] = True

    monkeypatch.setattr(controller, "inspect", lambda node: s)
    monkeypatch.setattr(controller, "scw", scw)
    controller.stop({"server": "id"})
    assert calls == [
        ("server", "stop"),
        ("ip", "detach"),
        ("ip", "get"),
        ("ip", "delete"),
        ("server", "update"),
    ]
    s["public_ips"] = [{"id": "ip", "tags": []}]
    with pytest.raises(RuntimeError, match="dedicated"):
        controller.stop({"server": "id"})
    assert len(calls) == 5


@pytest.mark.parametrize(
    "state,free,problem",
    [
        ("running", 5_000_000_000, "No progress"),
        ("running", 3_000_000_000, "Low space"),
        ("failed", 5_000_000_000, "Campaign state"),
        ("exited", 5_000_000_000, "completion marker"),
    ],
)
def test_watchdog_aborts(controller, monkeypatch, state, free, problem):
    ticks = iter(range(0, 10000, 100))
    monkeypatch.setattr(
        controller,
        "time",
        SimpleNamespace(sleep=lambda _: None, monotonic=lambda: next(ticks), strftime=lambda _: ""),
    )
    monkeypatch.setattr(controller, "mirror", lambda *a: None)
    controller.subprocess.check_output = lambda *a, **kw: f"{state}\n{free}\n100\n90 %, 2000 MiB, 50\n"
    (controller.MIRROR / "campaign.log").write_text("epoch 1")
    with pytest.raises(RuntimeError, match=problem):
        controller.watch(["fake"])


def test_completed_fit_mirror_verifies_bytes(controller):
    dst = controller.MIRROR / "campaign/xl48-17"
    dst.mkdir(parents=True)
    (dst / "scores.json").write_text(
        json.dumps(
            {
                "checkpoint_sha256": sha256(b"ok").hexdigest(),
                "prediction_sha256": sha256(b"ok").hexdigest(),
            }
        )
    )
    (dst / "best.pt").write_bytes(b"ok")
    (dst / "pred.npy").write_bytes(b"bad")
    controller.subprocess.run = lambda *a, **kw: None
    verified = set()
    with pytest.raises(RuntimeError, match="Bad local copy"):
        controller.mirror(["fake"], verified)
    assert not verified
    (dst / "pred.npy").write_bytes(b"ok")
    controller.mirror(["fake"], verified)
    assert verified == {"xl48-17"}
