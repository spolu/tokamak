"""E10-C8-B: boundary repeat control and Fourier attribution tests."""

import csv
from pathlib import Path

import numpy as np

from e10 import c8_boundary as b


def test_repeat_gap_is_not_a_sign_test():
    assert b.contrasts(0.5, 0.6, 0.63)["beyond"] == 0
    assert b.contrasts(0.5, 0.6, 0.66)["beyond"] == 1
    assert b.contrasts(0.5, 0.5, 0.5 - 1e-7)["beyond"] == 0


def test_signed_displacements_and_normalization():
    rng = np.random.default_rng(815)
    density = rng.normal(size=(17, 18, 24, 8))
    signal = b.ph.analytic(density)
    coeff = np.fft.fft(signal, axis=2).swapaxes(2, 3)[..., 1:13] / 24
    step = rng.normal(size=(16, 7, 18, 8))
    levels, changes = b.reference(coeff, step)
    actual = b.theory.mode_errors(
        b.theory.cross(signal[:-1], signal[1:])[:, None], step[..., None]
    )[:, 0]
    np.testing.assert_allclose(levels, actual, atol=2e-13)
    np.testing.assert_allclose(changes, b.products(signal, step), atol=2e-13)
    shift = rng.normal(size=(1, 7, 18, 8))
    np.testing.assert_allclose(changes, b.products(signal, step + shift), atol=2e-13)


def test_primary_windows_partition_six_complete_runs():
    folder = Path(__file__).resolve().parents[1] / "results/E10/c8/boundary"

    def rows(name):
        with (folder / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    main = {
        r["side"] + "-" + r["arm"]: r
        for r in rows("scores")
        if (r["window"], r["region"], r["z"], r["clock"], r["metric"])
        == ("late", "closed", "full", "nominal", "spatial")
    }
    assert len(main) == 6 and len(rows("audit")) == 6
    assert set(range(16)) == set(range(16)[b.WINDOWS["late"]]) | set(range(16)[b.WINDOWS["early"]])
    for arm, rec in main.items():
        subset = [r for r in rows("bands") if r["arm"] == arm]
        assert len(subset) == 15
        (full,) = [r for r in subset if r["band"] == "full"]
        np.testing.assert_allclose(float(full["half_vs_E"]), float(rec["half_vs_E"]), atol=1e-10)
        values = [r for r in rows("complex") if r["arm"] == arm]
        for k in ("origin_power", "E_error"):
            np.testing.assert_allclose(sum(float(r[k]) for r in values), 1, atol=1e-10)
        assert len(values) == 12
