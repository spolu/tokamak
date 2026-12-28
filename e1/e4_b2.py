"""E4-B2: matched C8 XL third-moment ablations. Explicit binding per fresh process."""

import hashlib
import sys

import numpy as np
import torch
from torch import nn

import xl_start
from forecast import data, e4_fields, e5, relative
from forecast.e5_inputs import require
from forecast.model import patchify, unpatchify
from freerun import e4_replay

predict = e4_replay.predict

BASE = "xl-c8-base"
RUNS = {name: (name, 3_200_000) for name in e4_fields.ARMS}
DEVICES = {name: (2 * i, 2 * i + 1) for i, name in enumerate(RUNS)}
PARAMETERS = dict(zip(RUNS, (28_067_128, 28_067_128, 28_084_552, 28_067_144), strict=True))
OBJECTIVE = relative.NAME
STOP = xl_start.STOP


def schedule(run):
    require(run in RUNS, "Unknown E4-B2 arm")
    return xl_start.schedule(BASE)


def rank_slice(run, rank):
    schedule(run)
    return xl_start.rank_slice(BASE, rank)


class HigherXL(nn.Module):
    """Split the widened patch projections so the original GEMMs stay identical at step 0."""

    def __init__(self, base, run):
        super().__init__()
        self.arm = e4_fields.ARMS[run]
        self.history, self.grid, self.variant = base.history, base.grid, base.variant
        self.encoder, self.condition, self.position = base.encoder, base.condition, base.position
        self.blocks, self.norm, self.decoder = base.blocks, base.norm, base.decoder
        width = self.encoder.out_features
        # Draw one portable bank in decoder order, with the usual Linear bounds.
        rng = np.random.default_rng([17, 3])
        bank = rng.uniform(-1.0, 1.0, size=(32, width + 1)) / width**0.5
        self.extra_out = nn.Linear(width, self.arm.count * 8)
        with torch.no_grad():
            rows = torch.from_numpy(bank[self.arm.start * 8 : self.arm.stop * 8].astype("f4"))
            self.extra_out.weight.copy_(rows[:, :-1])
            self.extra_out.bias.copy_(rows[:, -1])
        self.extra_in = None
        if self.arm.feedback:
            self.extra_in = nn.Linear(self.arm.count * 8, width, bias=False)
            nn.init.zeros_(self.extra_in.weight)

    def forward(self, history, geometry, controls):
        n = len(history)
        require(
            history.shape == (n, self.history, self.arm.inputs, *self.grid)
            and geometry.shape == (n, sum(data.STATIC.values()), *self.grid)
            and controls.shape == (n, len(data.CONTROLS)),
            "Wrong E4-B2 inputs",
        )
        x = self.encoder(patchify(history[:, :, :9].contiguous()))
        if self.extra_in is not None:
            x = x + self.extra_in(patchify(history[:, :, 9:]))
        geo = patchify(geometry)
        ctrl = controls[:, None, None, None, :].expand(*geo.shape[:-1], -1)
        static = self.condition(torch.cat((geo, ctrl), dim=-1))
        px, py, pz = self.position
        pos = px[:, None, None, :] + py[None, :, None, :] + pz[None, None, :, :]
        x = x + (static + pos.to(static.dtype))[:, None]
        for block in self.blocks:
            x = block(x)
        latest = self.norm(x[:, -1])
        return unpatchify(torch.cat((self.decoder(latest), self.extra_out(latest)), dim=-1))


def build(size):
    require(size in RUNS, "Unknown E4-B2 size")
    model = HigherXL(xl_start.build("xl-c8"), size)
    require(sum(p.numel() for p in model.parameters()) == PARAMETERS[size], "Projection size")
    return model


def parts(model):
    """Match the original XL parameter order separately from the M3 additions."""
    common, extra = hashlib.sha256(), hashlib.sha256()
    for name, value in model.named_parameters():
        stream = extra if name.startswith(("extra_in.", "extra_out.")) else common
        stream.update(value.detach().cpu().numpy().tobytes())
    return common.digest(), extra.digest()


def fingerprint(model):
    shared, extra = parts(model)
    return hashlib.sha256(shared + extra).hexdigest()


def initial_digests(control_sha256):
    """Pin x86 control bytes, not a Mac recreation. Check shared tensors and new rows locally."""
    out, bank = {}, {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        base = xl_start.build("xl-c8")
        shared = hashlib.sha256()
        for p in base.parameters():
            shared.update(p.detach().numpy().tobytes())
        for name in RUNS:
            torch.manual_seed(17)
            model = build(name)
            state = model.state_dict()
            for key, value in base.state_dict().items():
                require(torch.equal(state[key], value), "Changed shared initialization")
            if model.extra_in is not None:
                require(not torch.count_nonzero(model.extra_in.weight), "Nonzero extra encoder")
            for j, field in enumerate(model.arm.fields):
                rows = slice(8 * j, 8 * (j + 1))
                for key, param in model.extra_out.named_parameters():
                    tensor = param[rows].detach()
                    require(
                        torch.equal(bank.setdefault((field, key), tensor.clone()), tensor),
                        "Changed M3 decoder",
                    )
            local, extra = parts(model)
            require(local == shared.digest(), "Parameter order changed")
            out[name] = hashlib.sha256(bytes.fromhex(control_sha256) + extra).hexdigest()
    return out


def one_step(model, history, geometry, controls, targets, *, recompute=False):
    """FP32 mean of per-example, per-output spatial relative L2; aux has 9 in, 13 out."""
    net = getattr(model, "module", model)
    require(
        not recompute
        and history.shape == (len(history), 8, net.arm.inputs, *net.grid)
        and targets.shape == (len(history), 1, 9 + net.arm.count, *net.grid),
        "E4-B2 requires C8 H1",
    )
    y = targets[:, 0].float()
    pred = model(history, geometry, controls).float()
    require(pred.shape == y.shape, "Wrong prediction shape")
    num = torch.linalg.vector_norm(pred - y, dim=(-3, -2, -1))
    den = torch.linalg.vector_norm(y, dim=(-3, -2, -1))
    return (num / (den + relative.EPS)).mean()


def host(path, device, run):
    return e4_fields.Host(path, device, e4_fields.ARMS[run])


def bind():
    from forecast import e5_probe, e5_run, model, training

    callers = (e5_probe, e5_run, training)
    require(
        e5_probe.e5 is e5_run.e5 is e5
        and all(m.rollout_loss is model.rollout_loss for m in callers),
        "Unexpected configuration or already bound",
    )
    e5_probe.e5 = e5_run.e5 = sys.modules[__name__]
    for module in callers:
        module.rollout_loss = one_step
