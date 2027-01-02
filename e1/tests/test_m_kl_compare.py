"""Synthetic K/L evidence only. Stub the independently verified M222 history."""

import hashlib
import json
import runpy
import sys
from importlib import import_module
from types import SimpleNamespace

import pytest
from results.E5.grid.curves import load, read

import m_kl
from forecast import e5_panel, exports, kl

compare = import_module("results.E5.e5-kl.compare")
A, F, D, K, L = compare.LABELS
REV = "b" * 40
INITIAL = "a" * 64
STREAM = {str(n): {"interval": n} for n in range(10_000, 400_001, 10_000)}


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def panel(tmp_path):
    new = tmp_path / "new"
    root = new / "panel"
    sizes = [823] * 219 + [766]
    info = {
        "design": kl._design(),
        "sizes": sizes,
        "initial_sha256": INITIAL,
        "draw_sha256": hashlib.sha256(kl._draws(sizes).tobytes()).hexdigest(),
        "mean_gradient_norms": {"mse": 1.0, "relative": 4.0},
        "coefficient": 0.25,
    }
    put(root / "kl.json", info)
    put(root / "draws.json", dict.fromkeys(m_kl.RUNS, STREAM))
    put(root / "scales.json", {"private": "do not publish"})
    proofs = {"draws.json": "control", "cache/scales.json": exports.digest(root / "scales.json")}
    settings = {"seed": 17, "initial_sha256": INITIAL, "deterministic": True, "proofs": proofs}
    probe = {"revision": REV, "initial": dict.fromkeys(m_kl.RUNS, INITIAL), "rows": {}}
    for run in m_kl.RUNS:
        policy = m_kl.policy(run, info, exports.digest(root / "kl.json"))
        probe["rows"][run] = {
            "run": run,
            "size": run,
            "history": 4,
            "startup_mix": True,
            "ranks": 4,
            "local_batch": 2,
            "concurrent": True,
            "resume_exact": True,
            "warmup": 8,
            "steps": 100,
            "parity": {"relative": 0.001, "cosine": 0.999},
            "peak_bytes": 1,
            "device_bytes": 10,
            "objective": m_kl.LOSSES[run],
            "kl_policy": policy,
            "deterministic": True,
            "initial_sha256": INITIAL,
            "draw_sha256": "probe",
        }
        cfg = settings | {
            "run": run,
            "devices": list(m_kl.DEVICES[run]),
            "objective": m_kl.LOSSES[run],
            "kl_policy": policy,
            "proofs": proofs | {"draws.json": exports.digest(root / "draws.json")},
        }
        put(new / run / "identity.json", {"revision": REV, "settings": cfg})
    put(root / "preflight.json", probe)
    calibration = {key: info[key] for key in ("initial_sha256", "draw_sha256", "sizes")}
    return new, REV, {"settings": settings}, STREAM, "probe", calibration


def test_probe_identity_and_calibration_are_bound_separately(panel):
    new, *_, calibration = panel
    compare.verify_panel(*panel)
    with pytest.raises(ValueError, match="differ from F"):
        compare.verify_panel(*panel[:-1], calibration | {"draw_sha256": "0" * 64})
    probe = new / "panel/preflight.json"
    original = load(probe)
    data = load(probe)
    data["rows"][K]["kl_policy"]["alpha"] = 1.0
    put(probe, data)
    with pytest.raises(ValueError, match="Wrong preflight"):
        compare.verify_panel(*panel)
    put(probe, original)
    identity = new / L / "identity.json"
    data = load(identity)
    data["settings"]["kl_policy"]["penalty"]["weight"] = 0.3
    put(identity, data)
    with pytest.raises(ValueError, match="Changed fit contract"):
        compare.verify_panel(*panel)
    identity.unlink()  # A probe can precede its lane's identity.
    compare.verify_panel(*panel)
    path = new / "panel/kl.json"
    put(path, load(path) | {"coefficient": 0.5})
    with pytest.raises(ValueError, match="gradient coefficient"):
        compare.verify_panel(*panel)


def test_training_draws_and_packed_scales_match_a(panel):
    root = panel[0] / "panel"
    draws = root / "draws.json"
    put(draws, {K: {}, L: STREAM})
    with pytest.raises(ValueError, match="startup draws"):
        compare.verify_panel(*panel)
    put(draws, dict.fromkeys(m_kl.RUNS, STREAM))
    put(root / "scales.json", {})
    with pytest.raises(ValueError, match="Changed cache/scales"):
        compare.verify_panel(*panel)


def scan(counts, horizon, error):
    return {
        "origins": sum(counts),
        "mse": error,
        "lead_mse": [error] * horizon,
        "by_run": [
            {"sid": str(i), "origins": n, "errors": [[error] * 9] * horizon}
            for i, n in enumerate(counts)
        ],
    }


def record(folder, step, error, *, full=False):
    sha = hashlib.sha256(f"{folder.name}/{step}".encode()).hexdigest() if step else None
    curve = {
        "step": step,
        "scope": "full" if full else "monitor",
        "examples": step * 8,
        "checkpoint_sha256": sha,
        "training_s": step / 100,
        "train_loss": None if full else error,
        "valid_loss": error,
        "valid_h4_loss": error,
        "valid_lead_4": error,
    }
    data = {
        "curve": curve,
        "train": None if full else scan([16] * 220, 1, error),
        "validation": scan([759 if full else 16] * 16, 1, error),
        "four": scan([756 if full else 16] * 16, 4, error),
    }
    put(folder / ("scores" if full else "monitor") / f"{step:06}.json", data)
    return curve


def endpoint(folder, last, best):
    counts = [816] * 31 + [806] + [786] * 187 + [879]
    put(folder / "terminal_train.json", scan(counts, 1, 0.125))
    put(
        folder / "selection.json",
        {
            "terminal": last,
            "selected": best,
            "reason": "budget" if last["step"] == 400_000 else "early_stop",
            "draws": STREAM[str(last["step"])],
        },
    )


@pytest.fixture
def campaign(panel, monkeypatch, tmp_path):
    new, rev, reference, stream, probe, calibration = panel
    controls, df, pair, quad = (tmp_path / key for key in ("controls", "df", "pair", "quad"))
    put(controls / A / "identity.json", reference)
    put(controls / "panel/draws.json", {A: stream})
    put(controls / "panel/preflight.json", {"rows": {A: {"draw_sha256": probe}}})
    put(quad / "panel/fghi.json", calibration)
    cases = [SimpleNamespace(sid=str(i)) for i in range(220)]
    monkeypatch.setattr(e5_panel, "training", lambda: cases)
    monkeypatch.setattr(exports, "cohort", lambda name: cases[: 16 if name == "validation" else 32])
    sources = {A: controls, F: quad, D: df}
    rows = []
    for run, source in sources.items():
        folder = source / run
        for step in range(0, 400_001, 10_000):
            record(folder, step, 1 if not step else 0.5)
            if step and not step % 50_000:
                last = record(folder, step, 1 - step / 800_000, full=True)
        endpoint(folder, last, last)
        config = SimpleNamespace(RUNS=[run], schedule=lambda _: m_kl.schedule(K))
        part, _ = compare.collect(source, config, lambda *_: None)
        ranks = 2 if run == F else 4
        for row in part:
            row.update(ranks=ranks, optimizer_gpu_h=row["training_s"] * ranks / 3600)
        rows.extend(part)

    def verified(*args):
        assert args == (controls, df, pair, quad)
        return rows, sources

    monkeypatch.setattr(compare.m222, "verified", verified)
    return controls, df, pair, quad, new, rev


@pytest.fixture
def partial(campaign):
    new = campaign[-2]
    for run in (K, L):
        for step in range(0, 50_001, 10_000):
            record(new / run, step, 1 if not step else {K: 0.5, L: 0.25}[run])
    record(new / K, 50_000, 0.375, full=True)
    return campaign


def test_partial_matches_only_common_scopes_and_updates(partial):
    rows, pairs, terminal = compare.reduce(*partial)
    assert {r["run"] for r in terminal} == {A, F, D}
    assert {r["run"] for r in rows} == {A, F, D, K, L}
    for r in rows:
        ranks = 2 if r["run"] == F else 4
        assert r["optimizer_gpu_h"] == r["training_s"] * ranks / 3600
        assert r["targets"] == r["step"] * 8
    head = [r for r in pairs if r["baseline"] == K and r["alternative"] == L]
    assert len(head) == 5
    assert all(
        r["scope"] == "monitor" and r["lead4_wins"] == 16 and r["lead4_change"] == -0.5
        for r in head
    )
    ties = [
        r for r in pairs if r["baseline"] == A and r["alternative"] == K and r["scope"] == "monitor"
    ]
    assert len(ties) == 5 and all(r["reset_wins"] == 0 for r in ties)
    assert not any(r["alternative"] == L and r["scope"] == "full" for r in pairs)
    assert {r["baseline"] for r in pairs if r["alternative"] == K and r["scope"] == "full"} == {
        A,
        F,
        D,
    }


def test_same_total_does_not_imply_matched_full_windows(partial):
    path = partial[-2] / K / "scores/050000.json"
    data = load(path)
    cases = data["four"]["by_run"]
    cases[0]["origins"] -= 1
    cases[1]["origins"] += 1
    put(path, data)
    with pytest.raises(ValueError, match="Different validation windows"):
        compare.reduce(*partial)


def test_cli_exports_aggregates_and_plot(partial, tmp_path, monkeypatch):
    *inputs, rev = partial
    dest = tmp_path / "public"
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    pytest.importorskip("matplotlib")
    monkeypatch.setattr(
        sys, "argv", [compare.__file__, *map(str, inputs), str(dest), "--deployment", rev]
    )
    runpy.run_path(compare.__file__, run_name="__main__")
    assert {p.name for p in dest.iterdir()} == {
        "progress.csv",
        "matched.csv",
        "terminal.csv",
        "progress.png",
    }
    assert {r["run"] for r in read(dest / "terminal.csv")} == {A, F, D}
    for path in dest.glob("*.csv"):
        assert not any(k in path.read_text() for k in ("sha256", "sid", "do not publish"))


def test_terminal_is_not_best_reset_and_no_unmatched_pairs(campaign):
    folder = campaign[-2] / K
    full = []
    for step in range(0, 200_001, 10_000):
        record(folder, step, 1 if not step else 0.5)
        if step and not step % 50_000:
            full.append(record(folder, step, 0.5 if full else 0.25, full=True))
    endpoint(folder, full[-1], full[0])
    _, pairs, terminal = compare.reduce(*campaign)
    last = terminal[-1]
    assert (last["run"], last["reason"], last["step"]) == (K, "early_stop", 200_000)
    assert (last["reset"], last["train"]) == (0.5, 0.125)
    assert (last["selected_step"], last["selected_reset"]) == (50_000, 0.25)
    assert max(r["step"] for r in pairs if r["alternative"] == K) == 200_000
    assert not any(r["alternative"] == L for r in pairs)

    files = {
        str(p.relative_to(folder.parent)): {"bytes": p.stat().st_size, "sha256": exports.digest(p)}
        for p in folder.rglob("*.json")
    }
    for path in (folder / "monitor").glob("*.json"):
        sha = load(path)["curve"]["checkpoint_sha256"]
        if sha:
            files[f"{K}/recover/{path.stem}.pt"] = {"sha256": sha}
    ledger = folder.parent.parent / f"{K}-fit.ledger"
    ledger.write_text("\n".join(map(json.dumps, files.items())))
    assert compare.reduce(*campaign)[2] == terminal
    path = folder / "terminal_train.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        compare.reduce(*campaign)


def test_missing_or_reused_checkpoint_and_unfinished_ledger(campaign):
    new = campaign[-2]
    record(new / L, 10_000, 0.5)
    with pytest.raises(ValueError, match="Missing initial monitor"):
        compare.reduce(*campaign)
    record(new / L, 0, 1)
    path = new / L / "monitor/010000.json"
    put(path, load(campaign[0] / A / "monitor/010000.json"))
    with pytest.raises(ValueError, match="Reused checkpoint"):
        compare.reduce(*campaign)
    (new.parent / f"{L}-fit.ledger").touch()
    with pytest.raises(ValueError, match="Missing endpoint"):
        compare.reduce(*campaign)
