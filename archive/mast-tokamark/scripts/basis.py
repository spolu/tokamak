"""Matched real-basis controls for the four-block 12-mode Fourier operator."""

import math
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch import nn

from tokop.cli.budget import atomic_json
from tokop.cli.campaign import settings
from tokop.data.manufactured import STATS, fixture
from tokop.data.source import digest
from tokop.data.windows import features
from tokop.models.operator import Operator

PLAN = Path("configs/transfer.yaml")
PUBLIC = Path("artifacts/next/08-bases.json")
POINTS, PAD, RANK, LEARNED = 120, 8, 23, 18
N = POINTS + PAD * 2


def haar():
    """Unbalanced Haar tree on 23 contiguous leaves. Outer leaves include the reflection pad."""
    # Keep every coarse leaf visible after cropping; never waste a mode exclusively on padding.
    cuts = [0, *[PAD + round(i * POINTS / RANK) for i in range(1, RANK)], N]
    columns = [torch.full((N,), 1 / math.sqrt(N), dtype=torch.float64)]
    spans = [(0, RANK)]
    while spans:
        left, right = spans.pop(0)
        if right - left == 1:
            continue
        mid = (left + right) // 2
        a, b, c = cuts[left], cuts[mid], cuts[right]
        wave = torch.zeros(N, dtype=torch.float64)
        wave[a:b] = math.sqrt((c - b) / ((b - a) * (c - a)))
        wave[b:c] = -math.sqrt((b - a) / ((c - b) * (c - a)))
        columns.append(wave)
        spans.extend(((left, mid), (mid, right)))
    return torch.stack(columns, dim=1)


def frequencies(name, seed):
    if name == "cosine":
        return torch.arange(1, RANK)
    if name != "scattered":
        raise ValueError(name)
    g = torch.Generator().manual_seed(seed + 81000)
    return (1 + torch.randperm(N - 1, generator=g)[: RANK - 1]).sort().values


def basis(name, seed):
    """Orthonormal columns. All fixed bases include the same constant mode."""
    x = torch.arange(N, dtype=torch.float64)
    k = torch.arange(1, RANK, dtype=torch.float64)
    dc = torch.ones(N, 1, dtype=torch.float64) / math.sqrt(N)
    if name in ("cosine", "scattered"):
        k = frequencies(name, seed)
        q = torch.cos(math.pi * (x[:, None] + 0.5) * k / N)
    elif name == "fno12":
        phase = 2 * math.pi * x[:, None] * k[:11] / N
        q = torch.stack((torch.cos(phase), torch.sin(phase)), dim=2).flatten(1)
    elif name == "haar":
        return haar()
    elif name in ("random", "learned"):
        # Independent CPU generator: basis choice must not advance the model RNG.
        g = torch.Generator().manual_seed(seed + 82000)
        a = torch.randn(N, RANK - 1, dtype=torch.float64, generator=g)
        q, r = torch.linalg.qr(torch.cat((dc, a), dim=1), mode="reduced")
        q = q * r.diag().sign()
        return q[:, :LEARNED] if name == "learned" else q
    else:
        raise ValueError(name)
    return torch.cat((dc, q * math.sqrt(2 / N)), dim=1)


class RealMixer(nn.Module):
    """One channel matrix per direction. No padding or basis vector supplied as a feature."""

    def __init__(self, source, name, seed):
        super().__init__()
        self.pointwise = source.pointwise
        q = basis(name, seed).float().contiguous()
        self.learned = name == "learned"
        if self.learned:
            self.analysis = nn.Parameter(q.clone())
            self.synthesis = nn.Parameter(q.clone())
        else:
            self.register_buffer("fixed", q)
        w = source.spectral.detach()
        # Real FFT has no usable imaginary DC. Match the expected squared gain of each
        # nonzero Fourier pair (independent real and imaginary channel matrices).
        mats = torch.cat((w[:1, :, :, 0], math.sqrt(2) * w[1:].permute(0, 3, 1, 2).flatten(0, 1)))
        self.weight = nn.Parameter(mats[: q.shape[1]].contiguous().clone())

    def directions(self):
        if self.learned:
            return F.normalize(self.analysis, dim=0), F.normalize(self.synthesis, dim=0)
        return self.fixed, self.fixed

    def forward(self, x):
        a, b = self.directions()
        padded = F.pad(x.transpose(1, 2), (PAD, PAD), mode="reflect")
        coeff = (padded @ a).transpose(1, 2)
        mixed = torch.einsum("bmi,mio->bmo", coeff, self.weight)
        return F.gelu(self.pointwise(x) + b[PAD:-PAD] @ mixed)


def build(name, seed, architecture):
    torch.manual_seed(seed)
    if name in ("local", "dilated"):
        return Operator(name, **architecture)
    model = Operator("fno", **architecture)
    if name != "fno12":
        model.step.mix = nn.Sequential(*(RealMixer(block, name, seed) for block in model.step.mix))
    return model


def config(name):
    plan = yaml.safe_load(PLAN.read_text())
    spec = plan["basis"]
    if (spec["real_modes"], spec["learned_modes"], spec["pad"]) != (RANK, LEARNED, PAD):
        raise ValueError("Unexpected rank or padding")
    if name not in spec["new"] + spec["reference"]:
        raise ValueError(name)
    original = settings(Path(plan["reference"]))
    arch = original["models"]["local" if name in ("local", "dilated") else "fno12"].copy()
    arch.pop("kind")
    if arch.get("modes", 12) != 12 or arch["width"] != 32 or arch["depth"] != 4:
        raise ValueError("Wrong matched model")
    return {
        **original["training"],
        "protocol": "actuator",
        "future": "past",
        "frames": 1,
        "architecture": arch,
        "kind": name,
        "experiment": "basis",
    }


def rank(matrix, rtol):
    s = torch.linalg.svdvals(matrix.double())
    return {"rank": int((s > rtol * s[0]).sum()), "stable_rank": float(s.square().sum() / s[0].square())}


@torch.no_grad()
def ranks(model, name, rtol):
    """Rank of effective input and output spatial maps, not the nonlinear network."""
    if name in ("local", "dilated"):
        return []
    extension = F.pad(torch.eye(POINTS, dtype=torch.float64)[None], (PAD, PAD), mode="reflect")[0].T
    out = []
    for block in model.step.mix:
        if name == "fno12":
            a = b = basis(name, 0)
        else:
            a, b = block.directions()
        out.append(
            {"analysis": rank(a.double().T @ extension, rtol), "synthesis": rank(b[PAD:-PAD], rtol)}
        )
    return out


def audit():
    torch.set_num_threads(2)
    plan = yaml.safe_load(PLAN.read_text())
    spec = plan["basis"]
    w = fixture(3)
    batch = features(w, STATS, "command_only")
    result = {"script_sha256": digest(Path(__file__)), "plan_sha256": digest(PLAN), "models": {}}
    for name in spec["reference"] + spec["new"]:
        cfg = config(name)
        checks = []
        for seed in plan["seeds"]:
            model = build(name, seed, cfg["architecture"])
            count = sum(p.numel() for p in model.parameters())
            y = model(*batch)
            y.square().mean().backward()
            if not torch.isfinite(y).all() or any(
                p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()
            ):
                raise ValueError(f"{name}: nonfinite rollout/gradient")
            checks.append(ranks(model, name, spec["rank_rtol"]))
        inactive = 4 * 32**2 if name == "fno12" else 0
        # Normalization removes two radial scale freedoms per learned direction per block.
        radial = 4 * 2 * LEARNED if name == "learned" else 0
        result["models"][name] = {
            "parameters": count,
            "inactive_dc": inactive,
            "direction_scale_freedoms": radial,
            "initial_ranks_by_seed": checks,
        }
        if name in ("cosine", "scattered"):
            result["models"][name]["frequencies"] = [
                [0, *frequencies(name, s).tolist()] for s in plan["seeds"]
            ]
        print(name, count, "parameters", checks[0][:1])
    return result


if __name__ == "__main__":
    result = audit()
    atomic_json(PUBLIC, result)
