"""Offline XXL-D snapshots built from synthetic, ledger-backed scale measurements."""

import json
from dataclasses import asdict
from importlib import import_module
from itertools import combinations
from unittest.mock import Mock

import pytest
import test_e5_scale_compare as scale
from results.E5.grid.curves import load, read
from test_e5_scale_compare import SHA, STREAM, XL, D, L, dump

import e5_xxl_d as xxd
from forecast import exports, fit

compare = import_module("results.E5.e5-xxl-d.compare")
LONG, SHORT = xxd.RUNS
RUNS = (D, L, XL, LONG, SHORT)


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    root = tmp_path_factory.mktemp("controls")
    dfr = scale.panel(root / "dfr", (D,), compare.overlap.DEPLOYMENT)
    pair = scale.panel(root / "pair", (L, XL), compare.SCALE_DEPLOYMENT)
    for source, runs in ((dfr, (D,)), (pair, (L, XL))):
        path = source / "panel/preflight.json"
        probe = load(path)
        for run in runs:
            probe["rows"][run]["draw_sha256"] = compare.FIRST108
            if run != D:
                probe["two"][run]["draw_sha256"] = compare.FIRST108
            scale.scores(source, run, 400_000)
        dump(path, probe)
    return dfr, pair


def singleton(root, run, dfr):
    panel = root / "panel"
    plan = xxd.schedule(run)
    for name in ("scales.json", "persistence.json", "calibration.json"):
        dump(panel / name, load(dfr / "panel" / name))
    dump(panel / "draws.json", {run: {k: v for k, v in STREAM.items() if int(k) <= plan.updates}})
    identity = load(dfr / D / "identity.json")
    identity["revision"] = SHA
    identity["model"].update(width=1024, heads=32)
    cfg = identity["settings"]
    cfg.update(
        asdict(plan), run=run, world=8, devices=list(range(8)), initial_sha256=compare.INITIAL
    )
    cfg["proofs"]["draws.json"] = exports.digest(panel / "draws.json")
    dump(root / run / "identity.json", identity)
    row = load(dfr / "panel/preflight.json")["rows"][D]
    row.update(
        run=run,
        size=run,
        ranks=8,
        local_batch=1,
        concurrent=False,
        initial_sha256=compare.INITIAL,
        overlap_policy=xxd.policy(run),
    )
    initial = {"xxl": compare.INITIAL, run: compare.INITIAL}
    dump(panel / "preflight.json", {"rows": {run: row}, "initial": initial, "revision": SHA})
    return root


@pytest.fixture
def sources(history, tmp_path, monkeypatch):
    # The scale fixture uses roster index to generate distinct recovery hashes.
    monkeypatch.setattr(scale, "RUNS", RUNS)
    return (*history, *(singleton(tmp_path / run / "fits", run, history[0]) for run in xxd.RUNS))


def finish_short(root, dfr):
    scale.scores(root, SHORT, 200_000)
    folder = root / SHORT
    dump(folder / "terminal_train.json", load(dfr / D / "terminal_train.json"))
    full = [load(p)["curve"] for p in sorted((folder / "scores").glob("*.json"))]
    dump(
        folder / "selection.json",
        {
            "terminal": full[-1],
            "selected": fit.select(full),
            "draws": STREAM["200000"],
            "reason": "budget",
        },
    )
    files = {
        str(p.relative_to(root)): {"bytes": p.stat().st_size, "sha256": exports.digest(p)}
        for p in folder.rglob("*.json")
    }
    for path in (folder / "monitor").glob("*.json"):
        if int(path.stem):
            files[f"{SHORT}/recover/{path.stem}.pt"] = {
                "sha256": load(path)["curve"]["checkpoint_sha256"]
            }
    (root.parent / f"{SHORT}-fit.ledger").write_text(
        "".join(json.dumps(item) + "\n" for item in files.items())
    )


def test_history_only_then_independent_live_snapshots(sources, tmp_path, monkeypatch):
    dfr, pair, long, short = sources
    plot, sites = Mock(), Mock()
    monkeypatch.setattr(compare, "plot", plot)
    monkeypatch.setattr(compare.site_errors, "export", sites)
    missing, dest = tmp_path / "absent", tmp_path / "out"
    compare.export(dfr, pair, missing, missing, dest, SHA, [D, XL])
    assert len(read(dest / "progress.csv")) == 147 and len(read(dest / "matched.csv")) == 144
    assert sites.call_args.args[0] == {D: dfr, XL: pair}
    plot.assert_called_once()
    scale.scores(short, SHORT, 50_000)
    rows, matches, _ = compare.reduce(dfr, pair, missing, short, SHA)
    assert len(rows) == 147 + 7 and len(matches) == 144 + 3 * 6
    scale.scores(long, LONG, 10_000)
    rows, matches, replay = compare.reduce(*sources, SHA)
    assert not replay and len(rows) == 147 + 7 + 2
    assert [(r["baseline"], r["alternative"]) for r in matches if r["step"] == 10_000] == list(
        combinations(RUNS, 2)
    )
    assert all(r["ranks"] == (8 if r["run"] in xxd.RUNS else 4) for r in rows)
    assert all(r["optimizer_gpu_h"] == r["training_s"] * r["ranks"] / 3600 for r in rows)
    with pytest.raises(ValueError, match="Missing endpoint"):
        compare.reduce(*sources, SHA, [LONG])
    path = short / SHORT / "scores/050000.json"
    data = load(path)
    data["curve"]["training_s"] += 1
    dump(path, data)
    with pytest.raises(ValueError, match="Two optimizer clocks"):
        compare.reduce(*sources, SHA)


def test_both_budgets_paired_wins_and_ledgers(sources):
    dfr, pair, long, short = sources
    scale.scores(long, LONG, 400_000)
    finish_short(short, dfr)
    rows, matches, replay = compare.reduce(*sources, SHA, [L, LONG, SHORT])
    assert replay == {L: pair, LONG: long, SHORT: short}
    assert len(rows) == 4 * 49 + 25 and len(matches) == 6 * 48 + 4 * 24
    endpoints = [r["targets"] for r in rows if r["scope"] == "full" and r["train"] is not None]
    assert endpoints == [3_200_000] * 4 + [1_600_000]
    pair_rows = [r for r in matches if r["baseline"] == LONG and r["scope"] == "full"]
    assert [r["targets"] for r in pair_rows] == [400_000, 800_000, 1_200_000, 1_600_000]
    assert all(r["lead4_wins"] == 16 and r["reset_wins"] == 0 for r in pair_rows)
    assert pair_rows[-1]["four_change"] == pytest.approx(3 / 4 - 1)
    path = short / SHORT / "selection.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="checksum mismatch"):
        compare.reduce(*sources, SHA)
    (short.parent / f"{SHORT}-fit.ledger").unlink()
    assert len(compare.reduce(*sources, SHA)[0]) == len(rows)
    with pytest.raises(ValueError, match="Missing fit ledger"):
        compare.reduce(*sources, SHA, [SHORT])
    dump(path, load(path) | {"reason": "early_stop"})
    with pytest.raises(ValueError, match="Unexpected endpoint"):
        compare.reduce(*sources, SHA)


def test_disallow_reused_recovery_and_different_full_windows(sources):
    _, _, long, short = sources
    scale.scores(long, LONG, 10_000)
    scale.scores(short, SHORT, 50_000)
    full = short / SHORT / "scores/050000.json"
    record = load(full)
    counts = record["validation"]["by_run"]
    counts[0]["origins"] -= 1
    counts[1]["origins"] += 1
    dump(full, record)
    with pytest.raises(ValueError, match="Different validation windows"):
        compare.reduce(*sources, SHA)
    monitor = short / SHORT / "monitor/010000.json"
    record = load(monitor)
    other = load(long / LONG / "monitor/010000.json")
    record["curve"]["checkpoint_sha256"] = other["curve"]["checkpoint_sha256"]
    dump(monitor, record)
    with pytest.raises(ValueError, match="Reused checkpoint"):
        compare.reduce(*sources, SHA)


@pytest.mark.parametrize(
    "path,keys,value,error",
    [
        ("panel/preflight.json", ("revision",), "a" * 40, "deployment"),
        ("panel/preflight.json", ("initial", "xxl"), "1" * 64, "initialization"),
        ("panel/preflight.json", ("rows", SHORT, "concurrent"), True, "preflight"),
        ("panel/preflight.json", ("rows", SHORT, "local_batch"), 2, "preflight"),
        ("panel/preflight.json", ("rows", SHORT, "draw_sha256"), "2" * 64, "preflight"),
        ("panel/draws.json", (SHORT, "210000"), STREAM["210000"], "startup draws"),
        ("panel/draws.json", (SHORT, "200000"), {}, "startup draws"),
        ("panel/calibration.json", ("limits",), {}, "calibration"),
        (f"{SHORT}/identity.json", ("model", "heads"), 16, "fit contract"),
        (f"{SHORT}/identity.json", ("settings", "warmup"), 8000, "fit contract"),
        (f"{SHORT}/identity.json", ("settings", "world"), 4, "fit contract"),
        (
            f"{SHORT}/identity.json",
            ("settings", "overlap_policy", "penalty", "weight"),
            0.1,
            "fit contract",
        ),
    ],
)
def test_reject_changed_singleton_before_first_monitor(sources, path, keys, value, error):
    path = sources[-1] / path
    obj = target = load(path)
    for k in keys[:-1]:
        target = target[k]
    target[keys[-1]] = value
    dump(path, obj)
    with pytest.raises(ValueError, match=error):
        compare.reduce(*sources, SHA)


def test_long_requires_all_forty_intervals_and_preflight(sources):
    long = sources[2]
    path = long / "panel/draws.json"
    draws = load(path)
    del draws[LONG]["400000"]
    dump(path, draws)
    with pytest.raises(ValueError, match="startup draws"):
        compare.reduce(*sources, SHA)
    scale.scores(long, LONG, 0)
    (long / "panel/preflight.json").unlink()
    with pytest.raises(ValueError, match="Missing XXL-D preflight"):
        compare.reduce(*sources, SHA)
