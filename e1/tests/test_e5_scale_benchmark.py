from importlib import import_module

import pytest

from forecast import e5_repeat

benchmark = import_module("results.E5.e5-scale.benchmark")


def probe():
    def row(run, ranks, started, duration):
        return {
            "run": run,
            "ranks": ranks,
            "local_batch": 8 // ranks,
            "started": started,
            "seconds": duration,
            "targets_s": 800 / duration,
            "steps": 100,
            "warmup": 8,
            "predictions_s": 200,
            "save_s": 3,
            "peak_bytes": 4 * 2**30,
            "resume_exact": True,
            "resume_max_abs": 0.0,
            "restart_checks": {k: [] for k in e5_repeat.CHECKS},
            "parity": {"relative": 0.0001, "cosine": 0.99999},
        }

    return {
        "two": {"scale-l": row("scale-l", 2, 1, 8), "scale-xl": row("scale-xl", 2, 1, 12)},
        "rows": {"scale-l": row("scale-l", 4, 25, 6), "scale-xl": row("scale-xl", 4, 25, 8)},
    }


def test_efficiency_is_relative_to_each_size_at_two_ranks():
    l2, xl2, l4, xl4 = benchmark.measurements(probe())
    assert l2["efficiency_vs_two"] == xl2["efficiency_vs_two"] == 1
    assert l4["speedup_vs_two"] == pytest.approx(8 / 6)
    assert xl4["efficiency_vs_two"] == pytest.approx(0.75)
    assert xl4["optimizer_gpu_h_projected"] == pytest.approx(4 * 3_200_000 / 100 / 3600)


@pytest.mark.parametrize(
    "key,value",
    [("started", 12), ("started", 33), ("ranks", 2), ("targets_s", 120), ("resume_exact", False)],
)
def test_invalid_probes(key, value):
    data = probe()
    data["rows"]["scale-xl"][key] = value
    with pytest.raises(ValueError):
        benchmark.measurements(data)
