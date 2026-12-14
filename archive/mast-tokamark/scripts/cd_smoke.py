"""Disposable C2/D2 updates on the original M-0 pilot. No validation access."""

import json
import os
from pathlib import Path

import cd_data
import cd_model as cd
import m_batches as batches
import m_smoke
import torch
from m_objective import evictions

from tokop.cli.budget import atomic_json
from tokop.data.full import DATA, REPORT
from tokop.data.source import digest
from tokop.data.windows import PROFILES, Windows, normalization

CERT = Path("artifacts/m/CD2-smoke.json")
FILES = [Path(f"scripts/cd_{name}.py") for name in ("data", "physics", "model", "smoke")]


def initialize(name, seed, device, decoder, stats):
    if name not in cd.ARMS or seed not in range(17, 22):
        raise ValueError("Unplanned fit")
    torch.manual_seed(seed)
    net = cd.Model(name, decoder, *normalization(stats, PROFILES)).to(device)
    return net, torch.optim.AdamW(net.parameters(), lr=0.001), cd.Objective(decoder, name)


@torch.no_grad()
def invariants(net, x):
    net.eval()
    base = net(*x)

    def replace(v, n):
        out = v.clone()
        out[:, n:] = torch.where(v[:, n:].isfinite(), torch.nan, 1e4)
        return out

    altered = x._replace(profiles=replace(x.profiles, 6), sensors=replace(x.sensors, 6))
    late = net(*altered)
    for a, b in zip(base[1:4], late[1:4], strict=True):
        torch.testing.assert_close(a[:, :6], b[:, :6], atol=0, rtol=0)
    changed = net(*x._replace(actuators=replace(x.actuators, 20)))
    for a, b in zip((*base[:4], *base.diagnostics), (*changed[:4], *changed.diagnostics), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        if not a.isfinite().all():
            raise ValueError("Nonfinite inference")
    d = base.diagnostics
    if (
        (d.shell & ~(d.confined & d.physical)).any()
        or (d.physical & ~x.calibrated[:, None]).any()
        or d.defect.max() > 1e-4
    ):
        raise ValueError("Invalid conservative route")
    return base


def pilot():
    audit = batches.read(REPORT / "audit.json")
    path = DATA / "train.npz"
    if digest(path) != audit["sha256"]["train.npz"]:
        raise ValueError("Wrong pilot")
    w = Windows.load(path).take(slice(0, 1000))
    stats = batches.training_stats(pilot=True)
    data = batches.load(w, "train", audit["stats"], stats, "cpu", pilot=True)
    cd_data.attach({"train": data}, {"train": w})
    return audit["stats"], data, batches.objective(stats, "cpu")


def run():
    torch.set_num_threads(5)
    stats, data, decoder = pilot()
    idx = torch.randperm(len(data), generator=torch.Generator().manual_seed(17001))[:32]
    masks = evictions(len(data), 17, 1, "cpu")
    cert = {
        "software": {str(k): digest(k) for k in FILES},
        "metadata": digest(cd_data.PUBLIC),
        "pilot_windows": len(data),
        "sample_windows": len(idx),
        "seed": 17,
        "checks": {},
    }
    for name in cd.ARMS:
        net, opt, obj = initialize(name, 17, "cpu", decoder, stats)
        terms, norm = m_smoke.step(net, opt, data, idx, masks, obj, micro=4)
        if (
            not (terms.isfinite() & (terms > 0)).all()
            or norm <= 0
            or len(opt.state) != len(list(net.parameters()))
        ):
            raise ValueError("Incomplete train step")
        check = data.inputs.take(idx if net.step >= 4 else idx[:8])
        out = invariants(net, check)
        row = {
            "parameters": sum(p.numel() for p in net.parameters()),
            "checked_windows": len(check.profiles),
            "post_update_confined_windows": int(out.diagnostics.confined.any(1).sum()),
            "post_update_shell_windows": int(out.diagnostics.shell.any(1).sum()),
            "positive_objective_terms": True,
            "finite_gradients": True,
        }
        print(name, row, flush=True)
        cert["checks"][name] = row
    print(json.dumps(cert["checks"], indent=1))
    atomic_json(CERT, cert)


if __name__ == "__main__":
    os.umask(0o077)
    run()
