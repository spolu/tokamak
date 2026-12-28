"""E10-SEP-C: fixed callback transform, operator identity and guarded clock protocol."""

import json
from pathlib import Path

import numpy as np
import pytest
from forecast.exports import digest
from freerun import twins

from . import sep_phase as phase
from . import sep_trace as trace
from . import sep_turn as turn
from . import sep_turn_operator as op
from .surface_check import load_csv


def test_change_only_both_shifts(monkeypatch):
    proto = "\n".join(
        [".aux_profile = bc_shift_func_lo", ".aux_profile = bc_shift_func_up"] * 2
        + [f"fout[0] = -app->r0/app->q0*alpha(r, {s}app->Lz/2.0, 0.0, ctx);" for s in ("-", "")]
    )
    monkeypatch.setattr(twins, "deck", lambda x: x)
    alt = turn.deck(proto)
    assert alt.count("2.0*(-app->r0") == 2
    assert alt.replace("2.0*(-app", "-app").replace("ctx));", "ctx);") == proto
    with pytest.raises(ValueError):
        turn.deck(proto.replace("-app->Lz", "app->Lz"))


def manufactured(delta, transform):
    rng = np.random.default_rng(16)
    data = rng.normal(size=(9, 36, 24, 16, 8))
    upper = trace.face(data[8:9, :12, :, -1], 1)
    target = trace.project(upper, transform(op.shifts(delta)))
    data[8, :12, :, 0, :] = 0
    data[8, :12, :, 0][:, ..., [0, 1, 2, 4]] = target[0] * np.sqrt(8)
    return data


@pytest.mark.parametrize("delta", (-0.6, 0.6))
def test_guest_face_gate(delta):
    m = op.matrices(delta)
    for i, func in enumerate((lambda x: x, lambda x: x + 0.5, lambda x: 2 * x)):
        phi = manufactured(delta, func)[8]
        ratios = turn.residuals(phi, m)
        assert ratios[i] < 1e-10 and np.count_nonzero(ratios > 0.1) == 2
        if i == 2:
            assert turn.require_turn(phi, m)[2] < 1e-10
        else:
            with pytest.raises(ValueError, match="full-turn"):
                turn.require_turn(phi, m)


def test_native_operator_table():
    rows = load_csv(Path(__file__).resolve().parents[1] / "results/E10/sep/turn/operator.csv")
    assert len(rows) == len({(r["delta"], r["space"], r["edge"], r["k"]) for r in rows}) == 104
    for size, blocks in op.BLOCKS.items():
        assert sorted(i for b in blocks for i in b) == list(range(size))
    for r in rows:
        assert max(float(r["projection_A"]), float(r["projection_C"])) < 1e-9
        if r["k"] == "0":
            assert float(r["norm_C"]) == 1 and float(r["round_C"]) < 1e-9


@pytest.mark.parametrize(("job", "sid"), turn.JOBS.items())
def test_acks_and_outputs(tmp_path, monkeypatch, job, sid):
    monkeypatch.chdir(tmp_path)
    folder = Path("run/turn")
    folder.mkdir(parents=True)
    clock = tmp_path / "clock"
    clock.write_text("""#!/usr/bin/env python3
from pathlib import Path
import os,sys
assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
assert sys.argv[1:5]==['-g','-r','505','-o']
t=list(map(float,Path('targets.txt').read_text().splitlines()))
for i,u in enumerate(t):
    if i:
        dt=u-t[i-1]
        print('TWIN step',i,u,dt,dt,dt)
    print('TWIN frame',505+i,u,i,3*i,0,0,flush=True)
    assert int(input())==505+i
""")
    clock.chmod(0o700)
    row = {
        "origin": 505,
        "old_origin": 506,
        "observations": [502, 503, 504, 505],
        "origin_s": 505 * 2e-6,
        "targets": list(range(506, 522)),
        "targets_s": list(np.arange(506, 522) * 2e-6),
        "revision": twins.REVISION[:12],
    }
    delta = phase.SHAPES[sid]
    state = manufactured(delta, lambda x: 2 * x)
    monkeypatch.setattr(twins, "diagnostics", lambda *_: state)
    copies = {}
    for sp in ("ion", "elc"):
        f = folder / f"gkeyll_tcv_miller_scan_{sid}-{sp}_505.gkyl"
        f.write_bytes(b"fixture")
        copies[sp] = {"key": f.name, "sha256": digest(f)}
    published = []

    def publish(path):
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as rec:
                assert str(rec["branch"]) == "turn"
                assert json.loads(str(rec["info"]))["trace_abc"][2] < 1e-9
            path.unlink()
        published.append(path.relative_to(folder.parent).as_posix())

    records = turn.run(
        clock,
        folder,
        job,
        row,
        copies,
        np.broadcast_to(state, (17, *state.shape)),
        np.ones(9),
        op.matrices(delta),
        lambda: None,
        publish,
        lambda *args: None,
    )
    assert [r["steps"] for r in records] == list(range(17))
    assert published == [*(f"turn/{i:02}.npz" for i in range(17)), "turn/solver.log"]
    with pytest.raises(ValueError):
        turn.run(clock, folder, "pt-phase", row, copies, None, None, None, None, None, None)
