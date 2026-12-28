"""E4-C: four matched origin-only predictors, one frozen nine-field continuation."""

import hashlib
import json
import sys
from dataclasses import replace

import numpy as np
import torch
from torch import nn

import xl_start
from forecast import data, e5, e5_probe, e5_run, exports, relative, training
from forecast import kinetic_data as kd
from forecast.e5_inputs import require
from forecast.model import patchify, unpatchify

N, M, K, MK = ARMS = ("e4c-n", "e4c-m", "e4c-k", "e4c-mk")
SIDE = {N: (), M: ("m3",), K: ("kinetic",), MK: ("m3", "kinetic")}
RUNS = {arm: (arm, 640_000) for arm in ARMS}
DEVICES = {arm: (2 * i, 2 * i + 1) for i, arm in enumerate(ARMS)}
PARAMETERS = dict.fromkeys(ARMS, 28_902_696)
CONTINUATION = "xl-c8-base"
OBJECTIVE = relative.NAME
STOP = e5.STOP


def schedule(run):
    require(run in ARMS, "Unknown E4-C arm")
    return replace(
        xl_start.schedule(CONTINUATION),
        updates=80_000,
        warmup=1_600,
        select_at=tuple(range(10_000, 80_001, 10_000)),
    )


def rank_slice(run, rank):
    require(run in ARMS, "Unknown E4-C arm")
    return xl_start.rank_slice(CONTINUATION, rank)


class Initial(nn.Module):
    """The side projection affects only the last token at the observed origin."""

    def __init__(self, base):
        super().__init__()
        self.history, self.grid, self.variant = base.history, base.grid, base.variant
        self.encoder, self.condition, self.position = base.encoder, base.condition, base.position
        self.blocks, self.norm, self.decoder = base.blocks, base.norm, base.decoder
        self.side = nn.Linear(8 * kd.CHANNELS, self.encoder.out_features, bias=False)
        nn.init.zeros_(self.side.weight)

    def forward(self, history, geo, ctrl, side):
        n = len(history)
        require(
            history.shape == (n, 8, 9, *self.grid)
            and geo.shape == (n, sum(data.STATIC.values()), *self.grid)
            and ctrl.shape == (n, 3)
            and side.shape == (n, kd.CHANNELS, *self.grid),
            "Origin layout",
        )
        x = self.encoder(patchify(history))
        g = patchify(geo)
        c = ctrl[:, None, None, None, :].expand(*g.shape[:-1], -1)
        static = self.condition(torch.cat((g, c), dim=-1))
        px, py, pz = self.position
        pos = px[:, None, None, :] + py[None, :, None, :] + pz[None, None, :, :]
        x = x + (static + pos.to(static.dtype))[:, None]
        latest = x[:, -1] + self.side(patchify(side))
        x = torch.cat((x[:, :-1], latest[:, None]), dim=1)
        for block in self.blocks:
            x = block(x)
        return unpatchify(self.decoder(self.norm(x[:, -1])))


def build(size):
    require(size in ARMS, "Unknown E4-C arm")
    return Initial(xl_start.build("xl-c8"))


def common_initial(model):
    """Match the Linux XL control digest independently of the zero side projection."""
    names = list(model.named_parameters())
    name, side = names.pop()
    require(
        name == "side.weight" and side.shape == (544, 1568) and not torch.count_nonzero(side),
        "Expected zero-initialized kinetic columns",
    )
    common = hashlib.sha256()
    for _, parameter in names:
        common.update(parameter.detach().cpu().numpy().tobytes())
    return common.hexdigest()


def one_step(model, history, geo, ctrl, side, targets, *, recompute=False):
    require(not recompute and targets.shape == history[:, :1].shape, "Expected one target")
    return relative.relative_l2(model(history, geo, ctrl, side), targets[:, 0])


def continuation(cache, device):
    path = cache / "continuation.pt"
    info = json.loads((cache / "origin.json").read_bytes())["continuation"]
    require(exports.digest(path) == info["sha256"], "Continuation changed")
    state = torch.load(path, weights_only=True, map_location="cpu")
    kd.check_control(state, info, json.loads((cache / "scales.json").read_bytes()))
    model = xl_start.build("xl-c8")
    model.load_state_dict(state["model"], strict=True)
    return model.requires_grad_(False).eval().to(device)


class Host(e5_probe.Host):
    def __init__(self, path, device, arm, frozen):
        super().__init__(path, device, history=8)
        self.arm, self.frozen = arm, frozen
        self.origins = json.loads((path / "origins.json").read_bytes())
        require(self.origins == [list(range(0, n - 1, 5)) for n in self.sizes], "Sparse clock")
        self.starts = np.cumsum([0, *(len(row) for row in self.origins[:-1])])
        self.extra = {}
        self.side_buffers = {}
        for key in SIDE[arm]:
            a = np.load(path / (key + ".npy"), mmap_mode="c", allow_pickle=False)
            require(
                a.shape == (sum(map(len, self.origins)), kd.WIDTHS[key], *data.GRID)
                and a.dtype == np.dtype("<f4"),
                "Side cache layout",
            )
            self.extra[key] = torch.from_numpy(a)

    def side(self, ids, t):
        rows = np.asarray(ids)
        origins = np.asarray(t)
        require(
            rows.shape == origins.shape
            and rows.ndim == 1
            and rows.dtype.kind in "iu"
            and origins.dtype.kind in "iu"
            and np.all((rows >= 0) & (rows < len(self.sizes)))
            and np.all((origins >= 0) & (origins % 5 == 0))
            and np.all(origins + 1 < np.asarray(self.sizes)[rows]),
            "Non-simultaneous origin",
        )
        indices = torch.from_numpy((self.starts[rows] + origins // 5).astype(np.int64))
        result = torch.zeros((len(ids), kd.CHANNELS, *data.GRID), device=self.device)
        for key, arr in self.extra.items():
            slot = (key, len(ids))
            if slot not in self.side_buffers:
                self.side_buffers[slot] = torch.empty(
                    (len(ids), *arr.shape[1:]), pin_memory=self.device.type == "cuda"
                )
            buf = self.side_buffers[slot]
            torch.index_select(arr, 0, indices, out=buf)
            result[:, kd.SLICES[key]].copy_(buf)
        return result

    def batch(self, ids, targets, horizon=1):
        h, g, c, y = super().batch(ids, targets, horizon)
        return h, g, c, self.side(ids, np.asarray(targets) - 1), y

    def check(self, rank, world, guard):
        starts = np.cumsum([0, *self.sizes[:-1]])
        for i in range(rank, len(starts), world):
            guard()
            for j, t in enumerate((0, 5, 10)):
                h, g, c, side, y = self.batch([i], [t + 1])
                real = self.frames[starts[i] + max(0, t - 7) : starts[i] + t + 2].to(self.device)
                require(torch.equal(y[0, 0], real[-1]), "Startup target")
                require(torch.equal(h[0, 1 - len(real) :], real[:-1]), "Observed history")
                require(not torch.count_nonzero(h[0, : 9 - len(real)]), "Missing slots")
                require(
                    torch.equal(g[0], self.geo[i]) and torch.equal(c[0], self.ctrl[i]), "Controls"
                )
                for key, sl in kd.SLICES.items():
                    block = side[0, sl]
                    if key in self.extra:
                        value = self.extra[key][self.starts[i] + j].to(self.device)
                        require(torch.equal(block, value), "Side frame")
                    else:
                        require(not torch.count_nonzero(block), "Absent measurement")

    def targets(self, i, horizon, full):
        times = [t + 1 for t in self.origins[i] if t >= 31 and t + horizon < self.sizes[i]]
        require(len(times) >= 16 and horizon in (1, 4), "Scoring support")
        if full:
            return np.array(times)
        return np.array(times)[(2 * np.arange(16) + 1) * len(times) // 32]


def draw_batch(rng, sizes, batch, *, extra=None):
    require(batch == 8 and extra is None, "Uniform sparse B8 only")
    return kd.draw(rng, sizes)


def forecast(model, frozen, history, geo, ctrl, side, horizon):
    """No target argument. The propagator receives nine fields, never M3 or kinetics."""
    pred = model(history, geo, ctrl, side).float()
    yield pred
    for _ in range(1, horizon):
        history = torch.cat((history[:, 1:], pred[:, None]), dim=1)
        pred = frozen(history, geo, ctrl).float()
        yield pred


@torch.no_grad()
def benchmark(model, host, rank, world, guard):
    model.eval()
    begin = e5_probe.aligned_clock()
    total = torch.zeros((), device=host.device, dtype=torch.float64)
    count = 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(rank, len(host.sizes), world):
            guard()
            for h in (1, 4):
                for b in np.split(host.targets(i, h, False), 2):
                    *inputs, truth = host.batch([i] * len(b), b, h)
                    for j, pred in enumerate(forecast(model, host.frozen, *inputs, h)):
                        total += (pred.double() - truth[:, j]).square().mean()
                        count += len(b)
    torch.distributed.all_reduce(total)
    elapsed = e5_probe.slowest(begin, host.device)
    require(count * world == 220 * 16 * 5 and torch.isfinite(total).item(), "Benchmark coverage")
    return count * world / elapsed


@torch.no_grad()
def evaluate(model, host, cases, root, scales, markers, guard, *, horizon, full):
    model.eval()
    rows = []
    require(len(cases) == len(markers) == len(host.sizes), "Panel coverage")
    rank, world = torch.distributed.get_rank(), torch.distributed.get_world_size()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=host.device.type == "cuda"):
        for i in range(rank, len(cases), world):
            guard()
            t = host.targets(i, horizon, full)
            total = torch.zeros(horizon, 9, device=host.device, dtype=torch.float64)
            for j in range(0, len(t), 8):
                b = t[j : j + 8]
                *inputs, truth = host.batch([i] * len(b), b, horizon)
                for lead, pred in enumerate(forecast(model, host.frozen, *inputs, horizon)):
                    total[lead] += (pred.double() - truth[:, lead]).square().mean((2, 3, 4)).sum(0)
            rows.append(
                {
                    "sid": cases[i].sid,
                    "origins": len(t),
                    "target_sha256": hashlib.sha256(t.astype("<i8").tobytes()).hexdigest(),
                    "errors": (total / len(t)).cpu().tolist(),
                }
            )
    counts = [len(host.targets(i, horizon, full)) for i in range(len(cases))]
    return e5_run.collect(e5_run.gather(rows, cases), host.sizes, horizon, full, counts=counts)


class Once(nn.Module):
    """For one FP32 trajectory only; carry nine predicted fields, not side data."""

    history = 8

    def __init__(self, model, frozen, side):
        super().__init__()
        require(not model.training and not frozen.training, "Evaluation only")
        self.first, self.frozen, self.side = model, frozen, side
        self.endpoint = model.endpoint
        self.eval()

    def forward(self, history, geo, ctrl):
        if self.side is None:
            return self.frozen(history, geo, ctrl)
        side, self.side = self.side, None
        return self.first(history, geo, ctrl, side)


def initialize(model, host, i, run):
    require(len(run.frame) == host.sizes[i], "Replay run length")
    t = max(t for t in host.origins[i] if t + 100 < len(run.frame))
    require(0 <= len(run.frame) - t - 101 < 5 and t >= 99, "Shifted warm support")
    warm = replace(
        run, **{k: getattr(run, k)[: t + 101] for k in ("frame", "time_s", "revision", "fields")}
    )
    cold_model = Once(model, host.frozen, host.side([i], [0]))
    warm_model = Once(model, host.frozen, host.side([i], [t]))
    return cold_model, warm_model, warm


def settings(cache, run):
    spec = json.loads((cache / "origin.json").read_bytes())
    return {
        "startup": kd.policy(),
        "side": SIDE[run],
        "origin_sha256": exports.digest(cache / "origin.json"),
        "continuation_sha256": spec["continuation"]["sha256"],
        "side_scales": spec["scales"],
    }


def bind():
    """One fixed experiment per isolated torchrun process, never an implicit default."""
    from forecast import model

    callers = (e5_probe, e5_run, training)
    require(e5_probe.e5 is e5_run.e5 is e5, "Unexpected run binding")
    require(all(x.rollout_loss is model.rollout_loss for x in callers), "Unexpected loss binding")
    e5_probe.e5 = e5_run.e5 = sys.modules[__name__]
    for module in callers:
        module.rollout_loss = one_step
