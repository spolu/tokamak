from importlib import import_module

import pytest

from forecast import e5_repeat

bench = import_module("results.E5.e5-xxl-d.benchmark")


def probe(run):
    return {
        "run": run,
        "ranks": 8,
        "local_batch": 1,
        "warmup": 8,
        "steps": 100,
        "seconds": 8.0,
        "targets_s": 100,
        "predictions_s": 280,
        "save_s": 11,
        "peak_bytes": 6 * 2**30,
        "device_bytes": 80 * 2**30,
        "resume_exact": True,
        "resume_max_abs": 0.0,
        "restart_checks": {k: [] for k in e5_repeat.CHECKS},
        "parity": {"relative": 0.001, "cosine": 0.99999},
    }


def test_independent_projection():
    full, half = [bench.measurement(k, probe(k)) for k in bench.compare.RUNS]
    assert full["targets"] == 2 * half["targets"] == 3_200_000
    assert full["warmup_updates"] == 2 * half["warmup_updates"] == 8000
    assert full["optimizer_h_projected"] == 2 * half["optimizer_h_projected"] == 32_000 / 3600
    assert full["optimizer_gpu_h_projected"] == 8 * full["optimizer_h_projected"]
    assert full["peak_gib"] == 6


@pytest.mark.parametrize(
    "change",
    [
        {"ranks": 4},
        {"local_batch": 2},
        {"targets_s": 50},
        {"save_s": float("inf")},
        {"seconds": -8, "targets_s": -100},
        {"restart_checks": {}},
        {"resume_max_abs": 1e-8},
        {"peak_bytes": 72 * 2**30},
    ],
)
def test_invalid_measurement(change):
    with pytest.raises(ValueError, match="Invalid probe"):
        bench.measurement("xxd-16", probe("xxd-16") | change)
