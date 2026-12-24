"""Exercise the real parity failure branch with synthetic scalars and gradients. No DDP jobs."""

import json
from types import SimpleNamespace

import pytest
import torch

import xxl_parity
from forecast import e5_probe


@pytest.mark.parametrize(
    "problem",
    ["fp32", "bf16", "reference_gradient", "reduced_bf16_gradient", "finite_mismatch", None],
)
def test_parity_diagnostic_preserves_decision(monkeypatch, capsys, problem):
    model = torch.nn.Linear(2, 1)
    host = SimpleNamespace(batch=lambda *args: None)
    calls = []

    def gradient(module, batch, bf16):
        calls.append(bf16)
        loss = torch.tensor(1.1 if problem == "finite_mismatch" and bf16 else 1.0)
        grad = torch.ones(3)
        if problem == ("bf16" if bf16 else "fp32"):
            loss.fill_(float("nan"))
        if problem == ("reduced_bf16_gradient" if bf16 else "reference_gradient"):
            grad[-1] = float("inf")
        return loss, grad

    monkeypatch.setattr(e5_probe, "gradient", gradient)
    monkeypatch.setattr(e5_probe, "DistributedDataParallel", lambda model, **kw: model)
    monkeypatch.setattr(e5_probe.dist, "all_reduce", lambda loss: loss.mul_(2))
    monkeypatch.setattr(e5_probe.dist, "broadcast", lambda stats, src: None)
    monkeypatch.setattr(
        e5_probe, "run", lambda: e5_probe.parity(model, host, 0, 2, torch.device("cpu"))
    )
    if problem is None:
        network, stats = xxl_parity.run()
        assert network is model and stats["cosine"] > 0.99
        assert capsys.readouterr().out == ""
    elif problem == "finite_mismatch":
        with pytest.raises(ValueError, match="Parity failed"):
            xxl_parity.run()
        assert capsys.readouterr().out == ""
    else:
        with pytest.raises(ValueError, match="Nonfinite parity check"):
            xxl_parity.run()
        line = capsys.readouterr().out
        assert line.startswith("parity_failure ")
        report = json.loads(line.split(" ", 1)[1])
        if problem.endswith("gradient"):
            assert report[problem]["first_parameter"] == "bias"
            assert report[problem]["nonfinite"] == 1
            assert report["cosine"] == "nan"
        else:
            assert report[problem] == "nan"
            assert report["reference_gradient"]["norm_fp64"] == pytest.approx(3**0.5)
    assert calls == [False, True]


def test_other_rank_reports_broadcast_without_local_reference(monkeypatch, capsys):
    model = torch.nn.Linear(2, 1)
    host = SimpleNamespace(batch=lambda *args: None)
    monkeypatch.setattr(e5_probe, "gradient", lambda *args: (torch.tensor(1.0), torch.ones(3)))
    monkeypatch.setattr(e5_probe, "DistributedDataParallel", lambda model, **kw: model)
    monkeypatch.setattr(e5_probe.dist, "all_reduce", lambda loss: loss.mul_(2))
    monkeypatch.setattr(e5_probe.dist, "broadcast", lambda stats, src: stats.fill_(float("nan")))
    monkeypatch.setattr(
        e5_probe, "run", lambda: e5_probe.parity(model, host, 1, 2, torch.device("cpu"))
    )
    with pytest.raises(ValueError, match="Nonfinite parity check"):
        xxl_parity.run()
    row = json.loads(capsys.readouterr().out.split(" ", 1)[1])
    assert row["rank"] == 1 and "reference_gradient" not in row
    assert row["cosine"] == "nan" and row["reduced_bf16_gradient"]["nonfinite"] == 0


def test_diagnostics_do_not_mask_a_failure(monkeypatch, capsys):
    def fail():
        raise ValueError("Bad source")

    monkeypatch.setattr(e5_probe, "run", fail)
    with pytest.raises(ValueError, match="Bad source"):
        xxl_parity.run()
    assert capsys.readouterr().out == ""
    monkeypatch.setattr(xxl_parity, "failure_report", lambda err: 1 / 0)
    with pytest.raises(ValueError, match="Bad source"):
        xxl_parity.run()
    assert capsys.readouterr().out == "parity_diagnostic_error ZeroDivisionError\n"
