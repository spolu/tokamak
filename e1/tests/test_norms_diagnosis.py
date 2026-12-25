"""Numerical checks for the offline loss and cold timing diagnostics."""

import numpy as np
import pytest
import torch
from results.E5.norms.diagnosis import analyze

import xxl_norms
from freerun import startup_metrics as sm


def test_output_derivatives_reproduce_each_implemented_objective():
    rng = np.random.default_rng(413)
    y = torch.tensor(rng.normal(size=(1, 9, 3, 5, 2)), dtype=torch.float32)
    y[:, 1] = 0
    x = y + torch.tensor(rng.normal(size=y.shape), dtype=torch.float32)
    x[:, 2] = y[:, 2]
    x.requires_grad_()
    gradients = dict(analyze.gradients((x - y).detach().numpy()[0], y.numpy()[0]))
    assert tuple(gradients) == analyze.OBJECTIVES
    for name, g in gradients.items():
        loss = (x - y).square().mean() if name == "mse" else xxl_norms.objective(name, x, y)
        (grad,) = torch.autograd.grad(loss, x)
        np.testing.assert_allclose(g / x.numel(), grad[0].numpy(), rtol=1e-6, atol=1e-9)


def test_deficit_requires_an_uninterrupted_final_streak():
    x = np.zeros(74)
    x[23] = 0.5
    # Index zero ends at frame 100. Frame 123 still reaches half, frame 124 does not.
    assert analyze.deficit(x) == 124
    assert analyze.deficit(x[:-1]) is None
    x[-1] = 0.6
    assert analyze.deficit(x) is None
    with pytest.raises(ValueError):
        analyze.deficit([np.nan] * 100)


def test_cold_trace_uses_exact_frames_and_keeps_official_scores_separate():
    frame = np.arange(559)
    y = np.ones((559, 3, len(sm.TRACE)))
    y[:, 1, sm.TRACE.index("exb_turb")] = frame + 1
    x = y[1:].copy()
    x[:, 1, sm.TRACE.index("exb_turb")] = frame[1:] + 1
    x[399:499, 1, sm.TRACE.index("exb_turb")] *= -1
    x[399:499, 1, sm.TRACE.index("ne_rms")] = np.arange(100)
    z = {
        "frame": frame,
        "time_s": frame * 2e-6,
        "revision": frame >= 500,
        "channels": sm.TRACE,
        "metrics": sm.METRICS,
        "cells": sm.INTERIOR,
        "cold_trace": x,
        "truth_trace": y,
        **{
            f"{t}_{m}_values": np.ones((len(sm.METRICS), 34)) for t in ("age", "tail") for m in "BC"
        },
    }
    timing, windows = analyze.traces(z)
    assert timing["revision_frame"] == 500
    assert timing["age_official"] == 1
    assert timing["age_trace"] == pytest.approx(-1)
    (row,) = [r for r in windows if r["end"] == 499]
    assert row["ne_rms"] == pytest.approx(np.sqrt(np.mean(np.arange(100) ** 2)))
    assert windows[-1]["end"] == 558
    with pytest.raises(ValueError):
        analyze.traces(z | {"truth_trace": y[1:]})
