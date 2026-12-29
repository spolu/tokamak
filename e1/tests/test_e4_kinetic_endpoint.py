"""E4-C: frozen endpoint rule and kinetic-aligned warm references."""

import numpy as np
import pytest
from results.E4.kinetic import endpoint
from results.E5 import physics

from freerun import startup_metrics as sm


def test_endpoint_screen_requires_all_conditions():
    groups = np.repeat([1.2, 1.8], 8)
    base = np.full(16, 100.0)
    alt = np.full(16, 95.0)
    assert endpoint.decision(alt, base, groups, -0.01)["passes"]
    assert not endpoint.decision(alt + 0.001, base, groups, -1)["passes"]
    assert not endpoint.decision(alt, base, groups, 0)["passes"]
    few = np.full(16, 100.0)
    few[::2] = 60
    assert not endpoint.decision(few, base, groups, -1)["passes"]
    few[[1, 3]] = 90
    assert endpoint.decision(few, base, groups, -1)["passes"]
    # The overall gain can exceed 5% despite losing one elongation group.
    alt[:8] = 80
    alt[8:] = [99] * 7 + [108]
    result = endpoint.decision(alt, base, groups, -1)
    assert result["wins"] == 15 and not result["passes"]
    with pytest.raises(ValueError):
        endpoint.decision(alt[:-1], base[:-1], groups[:-1], -1)


def test_shift_changes_only_warm_references():
    raw = {"warm_C_values": 20, "tail_C_values": 30, "four_values": 40}
    for key in ("A_values", "B_flags", "B_se", "A_invalid"):
        raw[f"warm_{key}"] = 1
        raw[f"tail_{key}"] = 2
    for w in ("age", "tail"):
        assert physics.profile_view(raw, w, 4) is raw
    assert physics.profile_view(raw, "warm", 0) is raw
    aligned = physics.profile_view(raw, "warm", 4)
    for key, value in raw.items():
        changed = key.startswith(("tail_A_", "tail_B_"))
        assert aligned[key] == (1 if changed else value)
    assert raw["tail_B_se"] == 2
    with pytest.raises(ValueError, match="offset"):
        physics.profile_view(raw, "warm", 5)


@pytest.mark.parametrize("shift", range(5))
def test_reference_clock_rejects_leaked_future_and_shifted_cold(shift):
    n = 601 + shift
    truth = np.arange(n * 3 * len(sm.TRACE), dtype=float).reshape(n, 3, -1)
    z = {"frame": np.arange(n), "truth_trace": truth}
    for w, start in (("age", 400), ("warm", 501), ("tail", 501 + shift)):
        for suffix, block in (
            ("I", truth[493:501] if w == "warm" else truth[:1]),
            ("A", truth[start - 100 : start]),
            ("B", truth[start : start + 100]),
        ):
            x = np.zeros((len(sm.METRICS), 34))
            x[:3, [4, 11, 25]] = block[:, :, :3].mean(axis=0).T
            z[f"{w}_{suffix}_values"] = x
    assert endpoint.check_references(z) == 500
    for k in ("warm_I_values", "warm_A_values", "warm_B_values", "tail_B_values"):
        bad = z[k].copy()
        bad[0, 4] += 1
        with pytest.raises(AssertionError):
            endpoint.check_references(z | {k: bad})
