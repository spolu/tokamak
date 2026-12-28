"""CPU gates for diffusion evolution. Run alongside test_pilot.py."""

import itertools
import struct
from unittest.mock import patch

import msgpack
import numpy as np
import pytest
from crossover import AUDIT, MODES, PLAN, VIEWS, endpoints, placement
from phase import squared, state
from summarize import load
from test_pilot import FakeSolver
from trial import run, verify_diffusion


@pytest.mark.parametrize("mode", [10, 11, 12])
def test_dispatch(mode, tmp_path):
    n = 12 if mode == 12 else 1
    limit = 12 if mode == 12 else 0
    rhs = 3 * n
    direct = rhs if mode != 10 else 0
    checked = rhs if mode == 12 else 0
    counts = [mode, rhs, rhs, direct, direct, checked, checked]
    for i in range(1, len(counts)):
        bad = counts.copy()
        bad[i] += 1
        with pytest.raises(ValueError, match="dispatch"):
            verify_diffusion(bad, mode, rhs)
    target = 2 * n if limit else n
    proc = FakeSolver()
    start = list(proc.stdout)[:2]
    proc.stdout = iter(
        [
            *start,
            f"PILOT ready {mode} {limit} 0\n",
            *(
                f"PILOT step {i} {i} {target if i == 1 else 1} {target if i == 1 else 1} 1\n"
                for i in range(1, n + 1)
            ),
            f"PILOT counters {n} {rhs} 0 0 {2 * rhs}\n",
            "PILOT timers 10 5 1 1 1 1 1 .1 1 1 1 1\n",
            "PILOT diffusion " + " ".join(map(str, counts)) + "\n",
            f"PILOT done {900012 if limit else 506} {n}\n",
        ]
    )
    for sp in ("elc", "ion"):
        (tmp_path / (sp + ".bin")).touch()
    dg = np.ones((9, 36, 24, 16, 8))
    np.save(tmp_path / "reference.npy", dg)

    with patch("trial.subprocess.Popen", return_value=proc), patch("trial.observe", return_value=dg):
        run(tmp_path, "a", "0", mode, limit, (0, target), lambda *args: None)
    row, _ = load(tmp_path, "a", dg, 0, target)
    assert row["steps"] == n and row["rhs"] == rhs
    assert row["direct_calls"] == 2 * direct and row["audited_calls"] == 2 * checked


@pytest.mark.parametrize("kind,frame", [(1, 506), (3, 505), (3, 506)])
def test_phase_layout(tmp_path, kind, frame):
    file = tmp_path / "state.gkyl"
    meta = msgpack.packb(
        {
            "frame": frame,
            "time": 1.0,
            "Git_commit_hash": "6362e2a19fa5",
            "polyOrder": 1,
            "basisType": "gkhybrid",
        }
    )
    cells = (36, 24, 16, 12, 8)
    with file.open("wb") as out:
        out.write(struct.pack("<5sQQQ", b"gkyl0", 1, kind, len(meta)) + meta)
        out.write(struct.pack("<7Q10d2Q", 2, 5, *cells, *([0.0] * 5), *([1.0] * 5), 384, 1327104))
        if kind == 3:
            out.write(struct.pack("<12Q", 1, *([1] * 5), *cells, 1327104))
        out.write(struct.pack("<d", 1.25))
        out.truncate(out.tell() + 1327104 * 384 - 8)
    _, data = state(file, frame, 1.0)
    if frame == 506:
        assert data.size == 1327104 * 48 and data[0] == 1.25
    with pytest.raises(ValueError):
        state(file, frame, 1.1)


def test_balanced_pairs_reject_incomplete_or_unmatched_runs():
    trials = {
        k: {
            "mode": MODES[m - 10],
            "steps": 12 if m == 12 else 731,
            "rhs": 36 if m == 12 else 3210,
            "direct_calls": {10: 0, 11: 6420, 12: 72}[m],
            "audited_calls": 72 if m == 12 else 0,
            "us": 1.9984687177761977,
        }
        for k, m in (AUDIT | PLAN).items()
    }
    pairs = placement(trials)
    assert len(pairs) == 8
    for i, (stock, direct) in enumerate(pairs):
        assert stock["mode"] == "stock" and direct["mode"] == "direct"
        assert stock is trials[f"c{int(i in {0, 3, 5, 6})}-{i}"]
    trials["c1-3"]["us"] -= 0.00001
    with pytest.raises(ValueError, match="interval"):
        placement(trials)
    trials.pop("audit-2")
    with pytest.raises(ValueError, match="audits"):
        placement(trials)


def test_endpoint_coverage():
    rows = [
        {"a": a, "b": b, "field": field, "part": part, "relative_l2": 1e-5}
        for a, b in itertools.combinations(PLAN, 2)
        for field, part in VIEWS
    ]
    groups = endpoints(rows)
    assert len(groups) == 29
    assert all(list(map(len, v)) == [28, 64, 28] for v in groups.values())
    for invalid in (rows[1:], rows + rows[:1], [dict(rows[0], relative_l2=np.nan), *rows[1:]]):
        with pytest.raises(ValueError):
            endpoints(invalid)


def test_close_distributions():
    a = np.ones(10)
    b = a.copy()
    b[1] += 2**-50
    assert squared(a, b) == 2**-100
    b[0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        squared(a, b)
