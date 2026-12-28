"""CPU-only checks. Run with PYTHONPATH=.. inside gkeyll-gpu."""

import io
from unittest.mock import patch

import numpy as np
import pytest
from instrument import flux_source
from score import group, read_trials
from summarize import diffusion_rows, discrepancies, export, load
from trial import FIELDS, run, verify_step, verify_work

from e1.forecast.data import FIELDS as E3_FIELDS


def test_e3_field_order():
    assert (*FIELDS[:-1], "phi") == E3_FIELDS
    assert FIELDS[-1] == "field"


def test_production_grid():
    calls = "\n".join(
        f"launch<<<{k}, GKYL_DEFAULT_NUM_THREADS>>>();"
        for k in ("phase_range->volume", "vpar_range.volume")
    )
    fixed = flux_source(calls, False)
    for size, name in [(1327104, "phase_range->volume"), (1216512, "vpar_range.volume")]:
        assert f"1 + ({name} - 1) / GKYL_DEFAULT_NUM_THREADS" in fixed
        for volume in (size, size - 1, size + 1, 1, 257):
            blocks = 1 + (volume - 1) // 256
            assert (blocks - 1) * 256 < volume <= blocks * 256
    with pytest.raises(ValueError):
        flux_source(fixed, False)


def test_retries_and_clocks():
    assert verify_work([3, 14, 2, 1, 28], 3)["rhs"] == 14
    for bad in ([3, 15, 2, 1, 30], [3, 14, 2, 1, 26], [3, 14, 1, 3, 28]):
        with pytest.raises(ValueError):
            verify_work(bad, 3)
    assert verify_step([2, 5, 4, 2, 2], 2, 3, 0, 5) == (5, True)
    with pytest.raises(ValueError):
        verify_step([2, 5, 4, 3, 2], 2, 3, 0, 5)


class FakeSolver:
    def __init__(self):
        self.stdin = io.StringIO()
        self.stdout = iter(
            [
                "PILOT replay 0 1 0.02 0.01\n",
                "PILOT replay 1 1 0.02 0.01\n",
                "PILOT ready 0 0 0\n",
                "PILOT step 1 2e-6 2e-6 2e-6 2e-6\n",
                "PILOT counters 1 3 0 0 6\n",
                "PILOT timers 10 5 1 1 1 1 1 .1 1 1 1 1\n",
                "PILOT done 506 2e-6\n",
            ]
        )
        self.killed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def wait(self, timeout):
        return 0

    def kill(self):
        self.killed = True


@pytest.mark.parametrize("fail", [False, True])
def test_initial_readback_before_step(tmp_path, fail):
    for sp in ("elc", "ion"):
        (tmp_path / (sp + ".bin")).touch()
    dg = np.ones((9, 36, 24, 16, 8))
    np.save(tmp_path / "reference.npy", dg)
    proc = FakeSolver()
    files = []

    def publish(job, path):
        assert path.parent == tmp_path / job
        files.append(path.name)
        if path.name == "initial.npy":
            assert proc.stdin.getvalue() == ""
            if fail:
                raise OSError("readback failed")
        else:
            assert proc.stdin.getvalue() == "505\n"

    with patch("trial.subprocess.Popen", return_value=proc), patch("trial.observe", return_value=dg):
        args = (tmp_path, "a", "0", 0, 0, (0, 2e-6), publish)
        if fail:
            with pytest.raises(OSError, match="readback failed"):
                run(*args)
            assert proc.killed and proc.stdin.getvalue() == "" and files == ["initial.npy"]
        else:
            assert run(*args)["steps"] == 1
            assert files == ["initial.npy", "solver.log", "final.npy", "result.json"]
            row, final = load(tmp_path, "a", dg, 0, 2e-6)
            assert row["loop_s"] / row["us"] == 5
            assert np.array_equal(final, dg)
            (tmp_path / "a/solver.log").write_text("changed")
            with pytest.raises(ValueError, match="changed log"):
                load(tmp_path, "a", dg, 0, 2e-6)


def test_score_requires_matched_runs(tmp_path):
    row = {
        "steps": 1,
        "stage2": 1,
        "stage3": 1,
        "rhs": 6,
        "flux_calls": 12,
        "wall_s": 20,
        "loop_s": 10,
        "us": 2,
        "start_max_rel_l2": 1e-14,
    }
    rows = [dict(row, trial=f"full-{i}", mode="grid" if i % 2 else "stock") for i in range(8)]
    path = tmp_path / "timing.csv"
    export(path, rows)
    trials = read_trials(path)
    assert len(group(trials, True)["grid"]) == 4
    trials["full-7"]["us"] = 1.99
    with pytest.raises(ValueError, match="Unmatched"):
        group(trials, True)
    trials.pop("full-7")
    with pytest.raises(ValueError, match="placement"):
        group(trials, True)


def test_diffusion_records_require_both_species_and_all_blocks():
    lines = []
    for i in range(2):
        lines.extend(f"DIFF check {i} {t} 48 1" for t in (64, 128, 256))
        lines.extend(f"DIFF seconds {i} {r} .05 .03 .02 .04" for r in range(8))
    assert len(diffusion_rows("diff-0", lines)) == 16
    for bad in (lines[1:], lines[:-1], lines + lines, [lines[0].replace("48", "-1"), *lines[1:]]):
        with pytest.raises(ValueError):
            diffusion_rows("diff-0", bad)


def test_fluctuation_excludes_y_mean():
    dg = np.arange(9 * 2 * 3 * 4 * 8, dtype=float).reshape(9, 2, 3, 4, 8)
    shifted = dg.copy()
    shifted[..., 0] += 1
    pairs = list(discrepancies({"a": dg, "b": shifted}))
    assert len(pairs) == 27
    for p in pairs:
        assert (p["relative_l2"] == 0) == (p["part"] == "fluctuation")
