"""Hardware amendment: matched assignments, direct dispatch and observation barrier."""

import json
import threading
from pathlib import Path

import numpy as np
import pytest
from forecast.exports import digest
from freerun import twins

from . import sep_h100 as h
from . import sep_h100_run as run
from . import sep_turn_operator as op
from .test_sep_turn import manufactured


def test_driver(monkeypatch):
    proto = "\n".join(
        ["#include <rt_arg_parse.h>"]
        + [".aux_profile = bc_shift_func_lo", ".aux_profile = bc_shift_func_up"] * 2
        + [f"fout[0] = -app->r0/app->q0*alpha(r, {s}app->Lz/2.0, 0.0, ctx);" for s in ("-", "")]
        + [Path(twins.__file__).with_name("twins_loop.c").read_text()]
    )
    monkeypatch.setattr(twins, "deck", lambda x: x)
    a, c = [h.driver(proto, k) for k in "ac"]
    assert sum(i != j for i, j in zip(a.splitlines(), c.splitlines(), strict=True)) == 2
    assert a.count("miller_begin(11,") == 1 and a.count("bench_launch_mode(0)") == 2
    assert a.count("gkyl_gyrokinetic_update(app, proposed)") == 1
    assert "miller_diffusion_replay(op->diff" in a
    with pytest.raises(ValueError):
        h.driver(proto, "b")


def test_clock_rejects_silent_fallback():
    for line in ("PILOT diffusion 10 0 0 0 0 0 0", "PILOT diffusion 11 1 1 0 0 0 0"):
        q = h.Clock([0])
        q.event("SEP sample 0 0 0")
        q.event(line)
        with pytest.raises(ValueError, match="direct"):
            q.event("TWIN frame 505 0 0 0 0 0")
    q = h.Clock([0, 2])
    q.event("SEP sample 0 0 0")
    q.event("PILOT diffusion 11 0 0 0 0 0 0")
    q.event("TWIN frame 505 0 0 0 0 0")
    q.event("TWIN step 1 2 3 2 2")
    with pytest.raises(ValueError, match="replay"):
        q.event("SEP sample 1 6 1")


def test_gate(monkeypatch):
    keys = h.KEYS
    devices = [f"device-{i}" for i in range(8)]
    pids = {k: i + 25 for i, k in enumerate(keys)}
    text = "".join(f"{pids[k]}, {dev}\n" for k, dev in zip(keys, devices, strict=True))
    monkeypatch.setattr(run.subprocess, "check_output", lambda *a, **kw: text)

    class Publish:
        def save(self, name, report):
            assert name == "gate.json" and set(report["origins"]) == set(keys)
            self.proof = report["placement"]

    pub = Publish()

    def lane(binary, base, plan, ref, key, device, pub, gate, guard, note):
        assert binary == key[3] and ref == key[:2] and device == devices[keys.index(key)]
        gate(key, pids[key], {})
        assert len(pub.proof) == 8
        return key

    monkeypatch.setattr(run, "branch", lane)
    rows, proof = run.panel(
        {a: a for a in "ac"},
        None,
        None,
        {s: s for s in h.SIDES},
        devices,
        pub,
        lambda: None,
        lambda *a: None,
    )
    assert rows == {k: k for k in keys} and proof == pub.proof
    with pytest.raises(ValueError):
        run.resident(devices[::-1], pids)
    with pytest.raises(ValueError):
        h.placement(devices[:-1] + devices[:1])

    def fail(*args):
        if args[4] == keys[-1]:
            raise ValueError("aborted")
        return lane(*args)

    monkeypatch.setattr(run, "branch", fail)
    second = Publish()
    with pytest.raises((threading.BrokenBarrierError, ValueError)):
        run.panel(
            {a: a for a in "ac"},
            None,
            None,
            {s: s for s in h.SIDES},
            devices,
            second,
            lambda: None,
            lambda *a: None,
        )
    assert not hasattr(second, "proof")


@pytest.mark.parametrize("key", ["nt-a0", "pt-c1"])
def test_trajectory(tmp_path, monkeypatch, key):
    side = key[:2]
    sid = h.SIDES[side]
    delta = h.phase.SHAPES[sid]
    state = manufactured(delta, lambda x: x if key[3] == "a" else 2 * x)
    ref = {"times": np.arange(505, 522) * 2e-6, "origin": state, "matrices": op.matrices(delta)}
    monkeypatch.setattr(twins, "diagnostics", lambda *_: state)
    (tmp_path / "bases").mkdir()
    copies = {}
    for sp in ("elc", "ion"):
        f = tmp_path / "bases" / (side + "-" + sp + ".bin")
        f.write_bytes(b"synthetic")
        copies[sp] = {"sha256": digest(f), "key": sp + ".bin"}
    binary = tmp_path / "fixture"
    binary.write_text("""#!/usr/bin/env python3
from pathlib import Path
import os
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-synthetic'
times=list(map(float,Path('targets.txt').read_text().splitlines()))
for i,t in enumerate(times):
    if i:
        dt=t-times[i-1]
        print('TWIN step',i,t,dt,dt,dt)
    print('SEP sample',i,i*10,2 if i else 0)
    print('PILOT diffusion',11,i*5,i*5,i*5,i*5,0,0)
    print('TWIN frame',505+i,t,i,5*i,i,0,flush=True)
    assert int(input())==505+i
""")
    binary.chmod(0o700)
    checked = []

    class Pub:
        def send(self, path):
            checked.append(path.name)
            if path.suffix == ".npz":
                with np.load(path, allow_pickle=False) as rec:
                    r = json.loads(str(rec["info"]))
                    assert str(rec["branch"]) == key and r["flux"] == 2 * r["rhs"] == r["direct"]
                path.unlink()

    def gate(lane, pid, row):
        assert checked == ["00.log", "00.npz"] and lane == key and row["steps"] == 0

    history = run.branch(
        binary,
        tmp_path,
        {"data": {side: {"bases": copies}}},
        ref,
        key,
        "GPU-synthetic",
        Pub(),
        gate,
        lambda: None,
        lambda *a: None,
    )
    assert len(checked) == 35 and len(history) == 17 and history[-1]["rhs"] == 80
    assert sum(r["replays"] for r in history) == 32
    with pytest.raises(ValueError, match="trace"):
        h.diagnostics("nt-c0" if key[3] == "a" else "pt-a0", 1, state, ref)
