"""One disposable optimizer step per arm on a fixed training-only batch. Not a forecast evaluation."""

import json
import os
from pathlib import Path

import m_batches as batches
import torch
from m_model import Maximal
from m_objective import counts, evictions

from tokop.cli.budget import atomic_json
from tokop.data.full import DATA, REPORT
from tokop.data.source import digest
from tokop.data.windows import Windows


def step(model, opt, data, idx, panel, objective, *, micro, limit=None):
    """One effective batch, irrespective of how many GPU microbatches are needed."""
    model.train()
    opt.zero_grad(set_to_none=True)
    total = torch.zeros(3, device=idx.device)
    masks = panel.take(idx)
    target = data.targets(idx)
    denom = counts(target, masks)
    inputs = data.inputs.take(idx).apply(masks)
    for start in range(0, len(idx), micro):
        if limit is not None:
            limit.check()
        sl = slice(start, start + micro)
        out = model(*inputs.take(sl))
        parts = objective(out, target.take(sl), masks.take(sl), denom)
        parts.total().backward()
        total += torch.stack(parts).detach()
        del out, parts
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return total, norm


@torch.no_grad()
def invariants(model, inputs):
    # No label or EFIT availability argument is passed to the forward model.
    model.eval()
    out = model(*inputs)

    def replace(x, n):
        other = x.clone()
        other[:, n:] = torch.where(torch.isfinite(x[:, n:]), torch.nan, 1e4)
        return other

    altered = inputs._replace(profiles=replace(inputs.profiles, 6), sensors=replace(inputs.sensors, 6))
    late = model(*altered)
    for y, z in zip(out[1:], late[1:], strict=True):
        torch.testing.assert_close(y[:, :6], z[:, :6], atol=0, rtol=0)
    changed = model(*inputs._replace(actuators=replace(inputs.actuators, 20)))
    for y, z in zip(out[1:], changed[1:], strict=True):
        torch.testing.assert_close(y, z, atol=0, rtol=0)
    if model.contract == "P":
        torch.testing.assert_close(out.forecast, changed.forecast, atol=0, rtol=0)
    else:
        if torch.equal(out.forecast, changed.forecast):
            raise ValueError("No replay influence")
        late = model(*inputs._replace(actuators=replace(inputs.actuators, 100)))
        torch.testing.assert_close(out.forecast[:, :4], late.forecast[:, :4], atol=0, rtol=0)
    if not all(torch.isfinite(y).all() for y in out):
        raise ValueError("Nonfinite predictions")


def run():
    torch.set_num_threads(5)
    audit = json.loads((REPORT / "audit.json").read_text())
    path = DATA / "train.npz"
    if digest(path) != audit["sha256"]["train.npz"]:
        raise ValueError("Wrong training cohort")
    w = Windows.load(path).take(slice(0, 1000))
    stats = batches.training_stats(pilot=True)
    obj = batches.objective(stats, "cpu")
    data = batches.load(w, "train", audit["stats"], stats, "cpu", pilot=True)
    panel = evictions(len(data), 17, 1, "cpu")
    idx = torch.randperm(len(data), generator=torch.Generator().manual_seed(17001))[:32]
    checks = {
        "training_shots": 100,
        "windows": len(data),
        "sample_windows": len(idx),
        "supported_sensor_columns": int(stats["sensor_use"].sum()),
        "unique_supported_maps": len(data.field) - 1,
        "labeled_origins": int((data.map_index[:, -1] > 0).sum()),
        "code": {
            k: digest(Path("scripts") / (k + ".py"))
            for k in ("m_model", "m_objective", "m_payload", "m_batches", "m_smoke")
        },
        "checks": {},
    }
    for arm in "ABCD":
        for protocol in ("P", "PF"):
            torch.manual_seed(17)
            model = Maximal(arm, protocol)
            opt = torch.optim.AdamW(model.parameters(), lr=0.001)
            parts, norm = step(model, opt, data, idx, panel, obj, micro=4)
            if not torch.isfinite(parts).all() or not (parts > 0).all() or norm <= 0:
                raise ValueError("Bad objective")
            invariants(model, data.inputs.take(idx[:8]))
            row = {
                "parameters": sum(p.numel() for p in model.parameters()),
                "finite_gradients": True,
                "positive_loss_terms": True,
                "checked_prefixes": 8,
            }
            print(arm, protocol, row, flush=True)
            checks["checks"][arm + "-" + protocol] = row
    atomic_json(Path("artifacts/m/M-1-smoke.json"), checks)


if __name__ == "__main__":
    os.umask(0o077)
    run()
