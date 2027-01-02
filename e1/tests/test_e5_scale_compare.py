"""Synthetic, offline E5 scale evidence. No checkpoints or field payloads required."""

import json
from dataclasses import asdict
from importlib import import_module
from itertools import combinations
from unittest.mock import Mock

import pytest
import torch
from results.E5.grid.curves import load, read

import e5_scale
import m_overlap as mo
from forecast import big, e5_inputs, e5_panel, e5_repeat, exports, fit, startup, training

compare = import_module("results.E5.e5-scale.compare")
D, L, XL = RUNS = (mo.D, *e5_scale.RUNS)
SHA = "b" * 40
TRAIN = [case.sid for case in e5_panel.training()]
VALID = [case.sid for case in exports.cohort("validation")]
STREAM = {str(n): {"draw_sha256": f"{n:064x}"} for n in range(10_000, 400_001, 10_000)}


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def panel(root, runs, revision):
    folder = root / "panel"
    scales = {"markers": TRAIN}
    for name, n in (("fields", 9), ("geometry", 11), ("controls", 3)):
        scales[name] = {"mean": [0] * n, "std": [1] * n, "constant": [False] * n}
    dump(folder / "scales.json", scales)
    dump(folder / "persistence.json", {})
    dump(folder / "calibration.json", {})
    dump(folder / "draws.json", dict.fromkeys(runs, STREAM))
    probe = {"revision": revision, "initial": {}, "rows": {}}
    for run in runs:
        layout = mo.Panel(mo.DF) if run == D else e5_scale.Panel()
        settings = asdict(layout.schedule(run))
        settings.update(
            run=run,
            devices=layout.DEVICES[run],
            world=4,
            bf16=True,
            recompute=False,
            startup=startup.policy(180783, mix=True),
            initial_sha256=f"{RUNS.index(run):064x}",
            train_ids=TRAIN,
            validation_markers=VALID,
            early_stop=asdict(layout.STOP),
            monitor_per_run=16,
            objective="mse+realizability",
            overlap_policy=mo.policy(D),
            deterministic=e5_repeat.policy(),
            patch=(2, 2, 2),
            token_grid=(18, 12, 8),
            proofs={
                k: exports.digest(folder / k.split("/")[-1])
                for k in (
                    "cache/scales.json",
                    "cache/persistence.json",
                    "draws.json",
                    "calibration.json",
                )
            },
        )
        with torch.device("meta"):
            net = big.build({D: "m", L: "l", XL: "xl"}[run], history=4)
        identity = training.contract(
            net, e5_inputs.restore_scales(scales), revision=revision, settings=settings
        )
        dump(root / run / "identity.json", identity)
        probe["initial"][run] = settings["initial_sha256"]
        probe_keys = (
            "run",
            "history",
            "startup_mix",
            "initial_sha256",
            "deterministic",
            "objective",
        )
        row = {k: settings[k] for k in probe_keys}
        row.update(
            size=run,
            ranks=4,
            local_batch=2,
            concurrent=True,
            resume_exact=True,
            warmup=8,
            steps=100,
            parity={"relative": 0.001, "cosine": 0.999},
            peak_bytes=1,
            device_bytes=10,
            draw_sha256="f" * 64,
        )
        probe["rows"][run] = row
        if run != D:
            row["overlap_policy"] = mo.policy(D)
            probe.setdefault("two", {})[run] = row | {"ranks": 2, "local_batch": 4}
    dump(folder / "preflight.json", probe)
    return root


def scores(root, run, end):
    index = RUNS.index(run)
    value = index + 1
    shared = {case.sid for case in exports.cohort("train32")}
    counts = {}
    for keep, n in ((True, 26102), (False, 173963 - 26102)):
        ids = [sid for sid in TRAIN if (sid in shared) == keep]
        q, r = divmod(n, len(ids))
        counts.update({sid: q + (i < r) for i, sid in enumerate(ids)})

    def scan(ids, leads, full):
        rows = [
            {
                "sid": sid,
                "origins": counts.get(sid, 760 - len(leads)) if full else 16,
                "errors": [[x] * 9 for x in leads],
            }
            for sid in ids
        ]
        return {
            "by_run": rows,
            "origins": sum(r["origins"] for r in rows),
            "lead_mse": leads,
            "mse": sum(leads) / len(leads),
        }

    curves, files = [], {}
    for step in range(0, end + 1, 10_000):
        sha = f"{index + step:064x}" if step else None
        if step:
            files[f"{run}/recover/{step:06}.pt"] = {"sha256": sha}
        for full in (False, True):
            if full and step not in mo.schedule(D).select_at:
                continue
            four = scan(VALID, [1, 1, 1, 4 - index], full)
            curve = {
                "scope": "full" if full else "monitor",
                "step": step,
                "examples": 8 * step,
                "training_s": step * value,
                "checkpoint_sha256": sha,
                "train_loss": None if full else value,
                "valid_loss": value,
                "valid_h4_loss": four["mse"],
                "valid_lead_4": 4 - index,
            }
            curves.append(curve)
            record = {
                "curve": curve,
                "train": None if full else scan(TRAIN, [value], False),
                "validation": scan(VALID, [value], full),
                "four": four,
            }
            dump(root / run / ("scores" if full else "monitor") / f"{step:06}.json", record)
    if end == 400_000:
        dump(root / run / "terminal_train.json", scan(TRAIN, [value], True))
        dump(
            root / run / "selection.json",
            {
                "terminal": curves[-1],
                "selected": fit.select(curves),
                "draws": STREAM[str(end)],
                "reason": "budget",
            },
        )
        for path in (root / run).rglob("*.json"):
            files[str(path.relative_to(root))] = {
                "sha256": exports.digest(path),
                "bytes": path.stat().st_size,
            }
        (root.parent / f"{run}-fit.ledger").write_text(
            "".join(json.dumps(item) + "\n" for item in files.items())
        )


@pytest.fixture(scope="module")
def dfr(tmp_path_factory):
    root = panel(tmp_path_factory.mktemp("dfr") / "fits", (D,), compare.overlap.DEPLOYMENT)
    scores(root, D, 400_000)
    return root


@pytest.fixture
def pair(tmp_path):
    return panel(tmp_path / "fits", (L, XL), SHA)


def test_historical_only_then_partial_lanes(dfr, pair, tmp_path, monkeypatch):
    plot, sites = Mock(), Mock()
    monkeypatch.setattr(compare, "plot", plot)
    monkeypatch.setattr(compare.site_errors, "export", sites)
    dest = tmp_path / "out"
    compare.export(dfr, tmp_path / "absent", dest, SHA, [D])
    assert len(read(dest / "progress.csv")) == 49
    assert read(dest / "matched.csv") == []
    assert sites.call_args.args[0] == {D: dfr}
    plot.assert_called_once()
    scores(pair, L, 50_000)
    scores(pair, XL, 10_000)
    rows, matches, sources = compare.reduce(dfr, pair, SHA)
    assert not sources and len(rows) == 49 + 7 + 2
    assert all(r["ranks"] == 4 and r["optimizer_gpu_h"] == r["training_s"] * 4 / 3600 for r in rows)
    assert len(matches) == 8
    assert [(r["baseline"], r["alternative"]) for r in matches if r["step"] == 10000] == list(
        combinations(RUNS, 2)
    )
    (full,) = [r for r in matches if r["scope"] == "full"]
    assert full["targets"] == 400000 and full["baseline"] == D and full["alternative"] == L
    assert full["lead4_change"] == -0.25 and full["lead4_wins"] == 16
    assert full["four_change"] == pytest.approx(6 / 7 - 1) and full["reset_wins"] == 0
    with pytest.raises(ValueError, match="Missing endpoint"):
        compare.reduce(dfr, pair, SHA, [XL])
    path = pair / L / "scores/050000.json"
    record = load(path)
    record["curve"]["training_s"] += 1
    dump(path, record)
    with pytest.raises(ValueError, match="Two optimizer clocks"):
        compare.reduce(dfr, pair, SHA)


def test_terminal_ledgers_and_pair_coverage(dfr, pair):
    for run in (L, XL):
        scores(pair, run, 400_000)
    rows, matches, sources = compare.reduce(dfr, pair, SHA, RUNS)
    assert sources == {D: dfr, L: pair, XL: pair}
    assert len(rows) == 147 and len(matches) == 144
    full = [r for r in rows if r["scope"] == "full" and r["train"] is not None]
    assert [r["train"] for r in full] == [1, 2, 3]
    path = pair / L / "monitor/010000.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="checksum mismatch"):
        compare.reduce(dfr, pair, SHA)


@pytest.mark.parametrize(
    "path,keys,value,error",
    [
        ("panel/preflight.json", ("revision",), "a" * 40, "deployment"),
        ("panel/preflight.json", ("two",), {}, "probe layouts"),
        ("panel/preflight.json", ("initial", L), "0" * 64, "Reused initialization"),
        ("panel/preflight.json", ("two", L, "local_batch"), 2, "preflight"),
        (
            "panel/preflight.json",
            ("rows", XL, "overlap_policy", "penalty", "weight"),
            0.3,
            "preflight",
        ),
        ("panel/preflight.json", ("two", XL, "draw_sha256"), "1" * 64, "preflight"),
        ("panel/draws.json", (L, "20000"), {}, "startup draws"),
        ("panel/calibration.json", ("power",), 0, "calibration"),
        (f"{XL}/identity.json", ("model", "heads"), 10, "fit contract"),
        (
            f"{L}/identity.json",
            ("settings", "overlap_policy", "penalty", "weight"),
            0.1,
            "fit contract",
        ),
        (f"{L}/identity.json", ("settings", "devices"), [0, 1], "fit contract"),
        (f"{L}/identity.json", ("settings", "horizon"), 4, "fit contract"),
        (f"{XL}/identity.json", ("settings", "train_ids", 0), "other", "fit contract"),
    ],
)
def test_reject_changed_contract_before_first_monitor(dfr, pair, path, keys, value, error):
    obj = target = load(pair / path)
    for k in keys[:-1]:
        target = target[k]
    target[keys[-1]] = value
    dump(pair / path, obj)
    with pytest.raises(ValueError, match=error):
        compare.reduce(dfr, pair, SHA)


def test_no_new_scores_without_preflight(dfr, pair):
    scores(pair, XL, 0)
    (pair / "panel/preflight.json").unlink()
    with pytest.raises(ValueError, match="Missing scale preflight"):
        compare.reduce(dfr, pair, SHA)
