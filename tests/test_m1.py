from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from e0 import m1


def test_orthogonal_mean_and_real_modes():
    y = np.arange(24)
    x = 2 + 3 * np.cos(2 * np.pi * 4 * y / len(y)) + (-1.0) ** y
    delta = np.broadcast_to(x[None, None, :, None], (5, 3, 24, 2))
    assert_allclose(m1.split(delta), [9.5, 4, 5.5])
    expected = np.zeros(13)
    expected[[0, 4, 12]] = [4, 4.5, 1]
    assert_allclose(m1.modes(delta), expected, atol=1e-25)
    assert_allclose(m1.modes(delta[:, :, :-1]).sum(), m1.power(delta[:, :, :-1]))


def test_movement_ignores_static_profiles_and_counts_endpoints_once():
    x = np.array([3.0, 1.0, 2.0])[:, None, None, None]
    profile = np.arange(24)[None, None, :, None]
    result = m1.movement(x + profile)
    center = (3 + 1 + 1 + 2) / 4
    variance = np.mean((np.array([3, 1, 1, 2]) - center) ** 2)
    assert_allclose(result[:4], [2.5, 2.5, 0, variance])
    assert_allclose(result, m1.movement(x))
    assert_allclose(m1.movement((-1.0) ** np.arange(8)[:, None, None, None]), [4, 4, 0, 1, -1])


def test_mean_only_deletes_fluctuations_even_when_loss_improves():
    pattern = np.array([1.0, -1.0])[None, None, :, None]
    x = (-1.0) ** np.arange(6)[:, None, None, None] * pattern
    assert_allclose(m1.mean_only(x + 3), [1, 1, 1, -1])
    assert_allclose(m1.movement(x)[0], 4)
    assert_allclose(m1.mean_only(x + np.arange(6)[:, None, None, None])[0], 2)


def test_phase_rotation_and_time_bands():
    n = 64
    t = np.arange(n)[:, None, None, None]
    y = np.arange(24)[None, None, :, None]
    x = np.cos(2 * np.pi * 3 * y / 24 + np.pi * t / 2)
    # Four complete cycles (16 transitions) with no wraparound or amplitude change.
    angle, remainder = m1.phase_terms(x[:17])
    assert_allclose(angle[0, 3], 1)
    assert_allclose(remainder.sum(), 0, atol=1e-14)
    for i, j in enumerate((5, 23, 40, 61)):
        signal = np.cos(np.pi * (t + 0.5) * j / n)
        energy, error = m1.time_bands(signal)
        assert_allclose(energy / energy.sum(), np.eye(4)[i], atol=1e-24)
        assert_allclose(error / error.sum(), np.eye(4)[i], atol=1e-24)
        assert_allclose(energy.sum(), np.var(signal))
        assert_allclose(error.sum(), np.mean(np.diff(signal, axis=0) ** 2))


def test_equal_run_weights_and_localization(monkeypatch):
    monkeypatch.setattr(m1, "SHAPE", (3, 4, 1))
    std = np.arange(1, 10, dtype=float)
    rows = {}
    for i, n, amplitude in (("a", 240, 1), ("b", 320, 3)):
        frame = np.arange(n)
        rev = np.where(frame < 30, "old", "new")
        x = np.zeros((n, 9, 3, 4, 1), dtype=np.float32)
        x[:, :, 0] = amplitude * frame[:, None, None, None] * std[None, :, None, None]
        x[:8] = 100000  # The first eligible target is 8; the input endpoint at 7 must count.
        view = SimpleNamespace(core=x, extended=x, indices=range(8), shape=x.shape)
        assert m1.analyze(view, frame, rev, std)["field"][0, 0] > 1000
        x[7] = 0
        x[7, :, 0] = amplitude * 7 * std[:, None, None]
        rows[i] = m1.analyze(view, frame, rev, std)
        with pytest.raises(ValueError, match="consecutive"):
            m1.analyze(view, frame + (frame > 31), rev, std)
    result = m1.panel(rows, ("a", "b"), std)
    assert result["origins"] == 544
    assert_allclose(result["loss"], 5 / 3)
    assert_allclose(result["fields"]["elc_M1"]["inside_lcfs_contribution"], 5 / 3)
    assert_allclose(result["fields"]["elc_M1"]["outside_lcfs_contribution"], 0)
    assert_allclose(result["fields"]["ion_M1"]["final_200_mse"], 5 / 3)
    assert_allclose(result["fluctuation_loss"], 0)
    flat = result["remove_electron_m1_fluctuations_only"]
    assert_allclose(flat["loss"], result["loss"])
    assert flat["observed_fluctuation_lag_cosine"] is None
    assert_allclose(result["electron_error_share"]["radial"], [1, 0, 0])
    assert_allclose(result["electron_error_share"]["mode"], [1, 0, 0])
    assert_allclose(result["parallel_current"]["ion_to_electron_increment_rms"], 4 / 3)
    assert_allclose(result["parallel_current"]["species_increment_cosine"], 1)
    assert_allclose(result["time"]["revision_boundary"]["support_share"], (1 / 232 + 1 / 312) / 2)
    with pytest.raises(ValueError, match="repeated"):
        m1.panel(rows, ("a", "a"), std)


def test_no_training_or_test_run_in_validation(tmp_path):
    for sid in ("00192", "00008"):
        with pytest.raises(ValueError, match="Not in validation"):
            m1.run(tmp_path, tmp_path, sid, np.ones(9))
