"""Guard the short E10-SEP-B intervention and shared state clocks."""

from pathlib import Path

import numpy as np
import pytest
from freerun import twins

from . import sep_phase as phase
from .surface_check import load_csv


def test_matched_pair():
    assert len(phase.JOBS) == 4
    assert phase.options(phase.NT) == twins.options(phase.NT)
    assert phase.options(phase.PT) == phase.options(phase.NT).replace("-0.6", "0.6").replace(
        phase.NT, phase.PT
    )
    with pytest.raises(ValueError, match="existing NT"):
        phase.members(phase.NT)
    assert len(set(phase.members(phase.PT))) == 159
    clock = {
        "origin": 505,
        "origin_s": 0.00101,
        "revision": twins.REVISION[:12],
        "targets": list(range(506, 522)),
        "targets_s": list(np.arange(506, 522) * 2e-6),
    }
    assert len(phase.clocks(phase.PT, clock)) == 17
    with pytest.raises(ValueError):
        phase.clocks(phase.PT, {**clock, "origin_s": 0.001011})
    with pytest.raises(ValueError):
        phase.clocks(phase.PT, {**clock, "origin": 470})
    with pytest.raises(ValueError, match="previously completed"):
        phase.run(None, None, phase.NT, clock, "d0", None, None, None, None, None, None)


def test_driver_delta(monkeypatch):
    proto = "\n".join(
        [".aux_profile = bc_shift_func_lo", ".aux_profile = bc_shift_func_up"] * 2
        + [f"fout[0] = -app->r0/app->q0*alpha(r, {s}app->Lz/2.0, 0.0, ctx);" for s in ("-", "")]
    )
    monkeypatch.setattr(twins, "deck", lambda x: x)
    changed = phase.deck(proto)
    assert changed.splitlines()[-2].endswith(" - 0.5*app->Ly;")
    assert changed.splitlines()[-1].endswith(" + 0.5*app->Ly;")
    assert changed.replace(" - 0.5*app->Ly", "").replace(" + 0.5*app->Ly", "") == proto
    with pytest.raises(ValueError):
        phase.deck(proto.replace("-app->Lz", "app->Lz"))


@pytest.mark.parametrize(("job", "sid"), phase.JOBS.items())
def test_protocol_per_branch(tmp_path, monkeypatch, job, sid):
    """Use a synthetic clock, never a Gkeyll continuation, to check the publish handshake."""
    monkeypatch.chdir(tmp_path)
    branch = job.split("-")[1]
    d = Path("run") / branch
    d.mkdir(parents=True)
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
    state = np.ones((9, 36, 24, 16, 1))
    monkeypatch.setattr(twins, "diagnostics", lambda *_: state)
    published = []
    records = phase.run(
        clock,
        d,
        sid,
        row,
        branch,
        {},
        np.broadcast_to(state, (17, *state.shape)),
        np.ones(9),
        lambda: None,
        lambda f: published.append(f.relative_to(d.parent).as_posix()),
        lambda *args: None,
    )
    assert [r["steps"] for r in records] == list(range(17))
    assert published == [*(f"{branch}/{i:02}.npz" for i in range(17)), f"{branch}/solver.log"]


def test_native_cpu_preflight():
    p = Path(__file__).resolve().parents[1] / "results/E10/sep/phase"
    rows = load_csv(p / "operator.csv")
    assert len(rows) == 96 and all(
        float(r[k]) < 1.1e-13 for r in rows for k in ("sign", "permutation", "round_difference")
    )
    faces = load_csv(p / "operator-faces.csv")
    assert len(faces) == 6
    for r in faces:
        assert int(r["below_1e6_inverse"]) == (
            int(r["frames"]) if r["driver"] == "published" else 0
        )
