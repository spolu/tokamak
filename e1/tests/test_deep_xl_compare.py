"""Paired Deep XL reporting: validate the whole study before comparing held-out runs."""

import json
from dataclasses import asdict
from importlib import import_module

import numpy as np
import pytest

import deep_xl as dx
from forecast import e5_repeat, exports, startup

report = import_module("results.E5.deep-xl.compare")
terminal = import_module("results.E5.deep-xl.endpoint")


def test_pair_identity_initialization_and_both_rng_streams(tmp_path):
    ids = list(range(220))
    panel = tmp_path / "panel"
    panel.mkdir()
    draws = panel / "draws.json"
    serial = {
        run: {str(i): {"sampler": i} for i in range(10_000, 400_001, 10_000)} for run in dx.RUNS
    }
    draws.write_text(json.dumps(serial))
    initial = "d" * 64
    proof = {
        "revision": report.PIN,
        "initial": {dx.SIZE: initial},
        "rows": {k: {"objective": v, "initial_sha256": initial} for k, v in dx.LOSSES.items()},
    }
    (panel / "preflight.json").write_text(json.dumps(proof))
    for run in dx.RUNS:
        (tmp_path / run).mkdir()
        settings = asdict(dx.schedule(run)) | {
            "run": run,
            "devices": dx.DEVICES[run],
            "objective": dx.LOSSES[run],
            "world": 4,
            "initial_sha256": initial,
            "proofs": {"draws.json": exports.digest(draws)},
            "train_ids": ids,
            "startup": startup.policy(180783, mix=True),
            "deterministic": e5_repeat.policy(),
        }
        data = {
            "revision": report.PIN,
            "history": 8,
            "split": exports.PIN,
            "panel": "train220",
            "model": {"depth": 12, "width": 736, "heads": 23, "variant": "faft-zero"},
            "settings": settings,
        }
        (tmp_path / run / "identity.json").write_text(json.dumps(data))
    report.check_pair(tmp_path, ids)
    target = tmp_path / dx.REL / "identity.json"
    original = json.loads(target.read_bytes())
    for key, value in [
        ("devices", dx.DEVICES[dx.MSE]),
        ("objective", "mse"),
        ("history", 4),
        ("mlp_width", 2944),
        ("initial_sha256", "a" * 64),
        ("deterministic", {}),
    ]:
        changed = original | {"settings": original["settings"] | {key: value}}
        target.write_text(json.dumps(changed))
        with pytest.raises(ValueError):
            report.check_pair(tmp_path, ids)
    target.write_text(json.dumps(original))
    serial[dx.REL]["400000"]["sampler"] += 1
    draws.write_text(json.dumps(serial))
    with pytest.raises(ValueError, match="Unpaired draws"):
        report.check_pair(tmp_path, ids)


def test_endpoint_rejects_mismatched_clocks_and_contexts(tmp_path):
    ep = terminal.endpoint
    assert tuple(terminal.PAIR.values()) == tuple(report.LABELS)
    for run in dx.RUNS:
        assert ep.physics.schedule(run) == dx.schedule(run)
    params = {"cases": [], "slots": 8, "pair": terminal.PAIR, "alternative": dx.REL}
    with pytest.raises(ValueError, match="baseline or alternative"):
        ep.reduce_pair(*([tmp_path] * 5), **(params | {"alternative": dx.MSE}))
    with pytest.raises(ValueError, match="history"):
        ep.reduce_pair(*([tmp_path] * 5), **(params | {"slots": 4}))
    with pytest.raises(ValueError, match="matched context pair"):
        ep.thermal(tmp_path, [], slots=8, pair={"mse": dx.MSE, "relative": dx.MSE})
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"status": "complete", "revision": ep.PIN, "error": None}))
    with pytest.raises(ValueError, match="terminal ledger"):
        terminal.export(tmp_path, tmp_path, tmp_path, ledger, tmp_path)


def test_first_monitor_is_paired_by_run_not_row_order():
    first = import_module("results.E5.deep-xl.first")
    rows = [
        {"run": i, "lead_us": t, "model": model, "mse": t + (model == dx.MSE) * (i % 2)}
        for i in range(16)
        for t in (2, 4, 6, 8)
        for model in dx.RUNS
    ]
    a, b, wins = first.paired(rows[::-1])
    np.testing.assert_array_equal(a, b + 0.5)
    np.testing.assert_array_equal(wins, [8] * 4)
    with pytest.raises(ValueError, match="duplicate"):
        first.paired([rows[1], *rows[1:]])


def test_final_leads_use_matched_full_origins_and_checkpoint(tmp_path):
    first = import_module("results.E5.deep-xl.first")
    ids = [str(i) for i in range(16)]

    def panel(n, leads):
        rows = [{"sid": sid, "origins": n // 16, "errors": [[v] * 9 for v in leads]} for sid in ids]
        return {"by_run": rows, "origins": n, "lead_mse": leads}

    for run in dx.RUNS:
        for name in ("scores", "monitor"):
            (tmp_path / run / name).mkdir(parents=True)
        digest = ("a" if run == dx.MSE else "b") * 64
        curve = {
            "scope": "full",
            "step": 400000,
            "examples": 3200000,
            "checkpoint_sha256": digest,
            "valid_loss": 7,
            "valid_h4_loss": 2.5,
            "valid_lead_4": 4,
        }
        record = {
            "curve": curve,
            "validation": panel(12144, [7]),
            "four": panel(12096, [1, 2, 3, 4]),
        }
        path = tmp_path / run / "scores/400000.json"
        path.write_text(json.dumps(record))
        (tmp_path / run / "monitor/400000.json").write_text(
            json.dumps({"curve": {"checkpoint_sha256": digest}})
        )
    rows = list(first.lead_rows(tmp_path, ids, final=True))
    assert len(rows) == 128
    np.testing.assert_array_equal(first.paired(rows)[0], [1, 2, 3, 4])
    record["four"]["by_run"][0]["origins"] -= 1
    record["four"]["by_run"][1]["origins"] += 1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="four-step support"):
        list(first.lead_rows(tmp_path, ids, final=True))
    curve["checkpoint_sha256"] = "c" * 64
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="final checkpoint"):
        list(first.lead_rows(tmp_path, ids, final=True))


def test_cold_history_keeps_signed_flux_and_partial_last_bin():
    report_5mw = import_module("results.E5.deep-xl.five_mw")
    case = next(c for c in exports.cohort("validation") if c.sid == "00047")
    frame = np.arange(512)
    traces = {k: np.column_stack((frame[1:], -frame[1:])) for k in report_5mw.MODELS}
    rows = list(report_5mw.intervals(case, frame, frame >= 500, traces))
    assert len(rows) == 3 * 26
    for model in report_5mw.MODELS:
        bins = [r for r in rows if r["model"] == model]
        assert (bins[0]["first_frame"], bins[0]["last_frame"], bins[0]["ne"]) == (1, 20, 10.5)
        last = bins[-1]
        assert (last["first_frame"], last["last_frame"], last["exb_turb"]) == (501, 511, -506)
        assert last["revision_frame"] == 500
    traces[dx.MSE] = traces[dx.MSE][:-1]
    with pytest.raises(ValueError, match="Missing density"):
        list(report_5mw.intervals(case, frame, frame >= 500, traces))
    with pytest.raises(ValueError, match="revision"):
        list(report_5mw.intervals(case, frame, frame >= 0, traces))


def test_relative_changes_are_against_mse_at_matched_updates_only():
    p = np.ones((3, 16))
    scores = {
        (dx.MSE, "monitor", 0): p,
        (dx.REL, "monitor", 0): p,
        (dx.MSE, "monitor", 10_000): p * 2,
        (dx.REL, "monitor", 10_000): p,
        (dx.REL, "monitor", 20_000): p,
        (dx.MSE, "full", 50_000): p,
        (dx.REL, "monitor", 50_000): p,
    }
    (r,) = report.compare.comparisons(scores, pairs=((report.A, report.B),))
    assert r["baseline"] == dx.MSE and r["alternative"] == dx.REL
    assert r["targets"] == 80_000 and r["reset_change"] == -0.5 and r["lead4_wins"] == 16
