"""C2 and D2. Preserve the frozen M-1 modules, weights and audit dependencies."""

from typing import NamedTuple

import cd_physics as ph
import m_model as m
import m_objective as loss
import torch
import torch.nn.functional as F
from m_model import EPS, GROUPS, MODES, SENSORS, R, T, linear
from torch import nn

from tokop.models.operator import interpolation

ORDER = (0, 2, 3, 1, 4, 5)
ARMS = tuple(f"{arm}2.{stage}" for stage in ORDER for arm in "CD")
D, HEADS, DH, FF, DEPTH = 192, 6, 32, 256, 6


def gate(x, g):
    return (x.unflatten(-1, (HEADS, DH)) * g.sigmoid().unsqueeze(-1)).flatten(-2)


class Attention(nn.Module):
    rotate = m.Attention.rotate

    def __init__(self, temporal):
        super().__init__()
        self.temporal = temporal
        self.length = T if temporal else R
        self.qkv = linear(D, 3 * D)
        self.qnorm = nn.RMSNorm(DH, eps=EPS)
        self.knorm = nn.RMSNorm(DH, eps=EPS)
        self.out = linear(D, D)
        freq = 10000.0 ** (-torch.arange(0, DH, 2, dtype=torch.float32) / DH)
        phase = torch.outer(torch.arange(self.length, dtype=torch.float32), freq)
        self.register_buffer("cos", phase.cos()[:, None, :], persistent=False)
        self.register_buffer("sin", phase.sin()[:, None, :], persistent=False)

    def forward(self, x, g):
        q, k, v = self.qkv(x).reshape(-1, self.length, 3, HEADS, DH).unbind(2)
        q = self.rotate(self.qnorm(q)).transpose(1, 2)
        k = self.rotate(self.knorm(k)).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), is_causal=self.temporal)
        return self.out(gate(y.transpose(1, 2).reshape_as(x), g))


class Spectral(nn.Module):
    def __init__(self):
        super().__init__()
        w = D // GROUPS
        self.weight = nn.Parameter(torch.randn(MODES, GROUPS, w, w, 2) / w**0.5)

    def forward(self, x, g):
        ext = F.pad(x.reshape(-1, R, D).transpose(1, 2), (8, 8), mode="reflect")
        f = torch.fft.rfft(ext, dim=-1)[..., :MODES].transpose(1, 2)
        y = torch.einsum(
            "bmgi,mgio->bmgo", f.unflatten(-1, (GROUPS, D // GROUPS)), torch.view_as_complex(self.weight)
        )
        mixed = torch.fft.irfft(y.flatten(2), n=R + 16, dim=1)[:, 8:-8]
        return gate(mixed.reshape_as(x), g)


class Block(nn.Module):
    forward = m.SharedBlock.forward

    def __init__(self):
        super().__init__()
        self.pre_time = nn.RMSNorm(D, eps=EPS)
        self.pre_space = nn.RMSNorm(D, eps=EPS)
        self.pre_ff = nn.RMSNorm(D, eps=EPS)
        self.time_gate = linear(D, HEADS)
        self.space_gate = linear(D, HEADS)
        self.pointwise = linear(D, D)
        self.up = linear(D, 2 * FF)
        self.down = linear(FF, D)


def kernel(dst, src, valid, sigma):
    w = (-0.5 * ((dst.unsqueeze(-1) - src.unsqueeze(-2)) / sigma).square()).exp()
    w = w * valid.unsqueeze(-2)
    return w / w.sum(-1, keepdim=True).clamp_min(1e-12)


class Context(nn.Module):
    """Same low-rank cross-surface path in both families, alongside unrestricted mixing."""

    def __init__(self):
        super().__init__()
        self.reduce = linear(D, 24)
        self.lift = linear(26, D)
        self.gates = nn.Parameter(torch.full((4, D), -2.0))

    def forward(self, tokens, surface):
        rho, branch, valid, confidence = surface
        w = kernel(rho, rho, valid, 0.04)
        local = w @ self.reduce(tokens)
        features = torch.cat((local, rho[..., None], branch[..., None]), -1)
        return self.lift(features) * (valid * confidence)[..., None]


class Diagnostics(NamedTuple):
    confined: torch.Tensor  # [B,R] native sites on supported predicted surfaces at origin
    physical: torch.Tensor  # [B,R] thermodynamic route
    shell: torch.Tensor  # [B,R] conservative route
    limited: torch.Tensor  # [B] fraction of limited inventory updates on routed windows
    defect: torch.Tensor  # [B] maximum relative global balance defect on routed windows
    roughness: torch.Tensor  # [B] diffusivity regularization


class Result(NamedTuple):
    forecast: torch.Tensor
    profiles: torch.Tensor
    sensors: torch.Tensor
    equilibrium: torch.Tensor
    diagnostics: Diagnostics


def latent(anchor, delta):
    """Smooth positive SI anchor mapped to pre-softplus particle and energy coordinates."""
    t, n = anchor.unbind(-1)
    n = F.softplus(n / ph.N0, beta=6) + 0.02
    u = n * (F.softplus(t / ph.T0, beta=6) + 0.02)
    state = torch.stack((n, u), -1)
    raw = state + torch.log(-torch.expm1(-state))
    return ph.positive(raw + 2 * torch.tanh(delta))


def balance_error(initial, traj):
    with torch.no_grad():
        net = traj.sources.sum(2) - traj.faces[:, :, -1]
        total = initial.sum(1)[:, None]
        err = traj.inventory.sum(2) - (total + ph.DT * net.cumsum(1))
        return (err.abs() / total).amax((1, 2))


class ShellHead(nn.Module):
    """Global origin features produce all ten requests; limit once and integrate."""

    def __init__(self, conductive):
        super().__init__()
        self.init = linear(D + 1, 2)
        self.query = linear(D + 1 + 40, 64)
        self.rates = linear(64, 4)
        self.chi = linear(64, 1) if conductive else None
        self.register_buffer("centers", (torch.arange(ph.CELLS) + 0.5) / ph.CELLS, persistent=False)

    def forward(self, z, control, origin, norm, axis, calibrated):
        volume, area, ok = ph.shells(norm, axis)
        rho, _, inside, _ = origin
        centers = self.centers.expand(len(z), -1)
        pool = kernel(centers, rho, inside, 0.05)
        # Reject inadequate chord coverage instead of making up core or edge values.
        ok = ok & calibrated & (pool.sum(-1) > 0.99).all(1) & (inside.sum(1) >= 12)
        h = torch.cat((pool @ z, centers[..., None]), -1)
        state = ph.positive(self.init(h))
        features = torch.cat(
            (h[:, None].expand(-1, T, -1, -1), control[:, :, None].expand(-1, -1, ph.CELLS, -1)), -1
        )
        y = F.silu(self.query(features))
        flow, source = self.rates(y).chunk(2, -1)
        scale = volume[:, None, :, None] / (T * ph.DT)
        flow, source = flow * scale, source * scale
        rough = volume.new_zeros(len(z))
        if self.chi is not None:
            chi = F.softplus(self.chi(y[:, :, :-1]).squeeze(-1))
            heat = ph.conduction(state, volume, area, chi)
            flow = flow + F.pad(torch.stack((torch.zeros_like(heat), heat), -1), (0, 0, 0, 1))
            rough = chi.diff(dim=1).abs().mean((1, 2)) + chi.diff(dim=2).abs().mean((1, 2))
        initial = state * volume[..., None]
        traj = ph.advance(initial, flow, source)
        end = traj.inventory / volume[:, None, :, None]
        limited = (traj.limiter < 1).float().mean((1, 2, 3))
        return end, ok, limited * ok, balance_error(initial, traj) * ok, rough * ok


class Model(nn.Module):
    context = m.Maximal.context
    contract = "P"

    def __init__(self, name, decoder, mean, std):
        super().__init__()
        if name not in ARMS:
            raise ValueError("Unplanned C2/D2 arm")
        self.name = name
        self.step = ORDER.index(int(name[-1]))
        self.profile_in = linear(7, D)
        self.sensor_in = linear(2 * SENSORS, D)
        self.positions = nn.Parameter(0.02 * torch.randn(T, D))
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.final = nn.RMSNorm(D, eps=EPS)
        self.recover = linear(D, 2)
        self.global_heads = linear(D, SENSORS + 259)
        self.actuator = linear(160, 16)
        self.leads = nn.Parameter(0.02 * torch.randn(T, 8))
        self.predict = nn.Sequential(linear(D + 40, 64), nn.SiLU(), linear(64, 2))
        spatial_seed = torch.randint(0, 2**31, (), device="cpu").item()
        self.temporal = nn.ModuleList(Attention(True) for _ in self.blocks)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(spatial_seed)
            self.spatial = nn.ModuleList(
                Attention(False) if name[0] == "D" else Spectral() for _ in self.blocks
            )
        # Fixed transforms from training only. Stored once in the fingerprinted payload.
        for key in ("mean", "std", "basis"):
            self.register_buffer(key, getattr(decoder, key), persistent=False)
        for key, value in (("xmean", mean), ("xstd", std)):
            self.register_buffer(key, torch.as_tensor(value, dtype=torch.float32), persistent=False)
        if self.step >= 2:
            self.link = Context()
        if self.step >= 3:
            self.residual = linear(D + 40, 2)
        if self.step >= 4:
            self.transport = ShellHead(self.step == 5)

    @torch.no_grad()
    def geometry(self, codes):
        # Do not let profile error reward an unphysical coordinate transformation.
        v = codes * self.std + self.mean
        return (v[..., :256] @ self.basis).unflatten(-1, (65, 65)), v[..., 256:]

    def forward(self, history, sensors, radii, trace, times, cut, height, calibrated):
        span = radii[:, -1:] - radii[:, :1]
        native = (radii - radii[:, :1]) / span
        grid = torch.linspace(0, 1, R, device=radii.device, dtype=radii.dtype).expand_as(native)
        project = interpolation(grid, native)
        features, anchor = m.history_features(history, native, grid)
        valid = sensors.isfinite()
        magnetic = self.sensor_in(
            torch.cat((sensors.masked_fill(~valid, 0), valid.to(sensors.dtype)), -1)
        )
        x = self.profile_in(features) + (magnetic + self.positions)[:, :, None]
        for j, (block, temporal, spatial) in enumerate(
            zip(self.blocks, self.temporal, self.spatial, strict=True)
        ):
            if j == 2 and self.step >= 1:
                early = self.final(x)
                code = self.global_heads(early.mean(2))[..., SENSORS:]
                if self.step >= 2:
                    psi, geom = self.geometry(code)
                    chords = torch.cat((radii[:, :1] + grid * span, radii), -1)
                    both, norm = ph.surfaces(psi, geom, chords, height)
                    surface = ph.Surface(*(v[..., :R] for v in both))
                    confined_native = both.inside[:, -1, R:]
                    rho_native = both.rho[:, -1, R:]
                    context = self.link(early, surface)
            if j >= 2 and self.step >= 2:
                x = x + self.link.gates[j - 2].sigmoid() * context
            x = block(x, temporal, spatial)
        z = self.final(x)
        profiles = m.observe(self.recover(z), project)
        measurements, late = self.global_heads(z.mean(2)).split((SENSORS, 259), dim=-1)
        if self.step == 0:
            code = late
        control = self.context(trace, times, cut)
        state = z[:, -1:].expand(-1, T, -1, -1)
        query = torch.cat((state, control[:, :, None].expand(-1, -1, R, -1)), -1)
        delta = m.observe(self.predict(query), project)
        forecast = anchor + delta
        confined = physical = shell = torch.zeros_like(radii, dtype=torch.bool)
        limited = defect = rough = radii.new_zeros(len(z))
        if self.step >= 2:
            origin = ph.Surface(*(v[:, -1] for v in surface))
            confined = confined_native
        if self.step >= 3:
            physical = calibrated[:, None].expand_as(radii)
            obs = 0.15 * m.observe(self.residual(query), project).tanh()
            direct = latent(anchor * self.xstd + self.xmean, delta)
            if self.step >= 4:
                end, ok, limited, defect, rough = self.transport(
                    z[:, -1], control, origin, norm, geom[:, -1, :2], calibrated
                )
                shell = ok[:, None] & confined
                weights = kernel(
                    rho_native,
                    self.transport.centers.expand(len(z), -1),
                    torch.ones_like(end[:, 0, :, 0], dtype=torch.bool),
                    1 / ph.CELLS,
                )
                direct = torch.where(shell[:, None, :, None], weights[:, None] @ end, direct)
            decoded = (ph.observables(direct) - self.xmean) / self.xstd + obs
            forecast = torch.where(physical[:, None, :, None], decoded, forecast)
        return Result(
            forecast,
            profiles,
            measurements,
            code,
            Diagnostics(confined, physical, shell, limited, defect, rough),
        )


class Objective(nn.Module):
    def __init__(self, decoder, name):
        super().__init__()
        self.decoder = decoder
        self.step = ORDER.index(int(name[-1]))

    def forward(self, pred, target, masks, denom):
        parts = self.decoder(pred, target, masks, denom)
        if self.step == 0:
            return parts
        field, g = self.decoder.decode(pred.equilibrium)
        gauge = ph.consistency(field, g, self.decoder.scales)
        valid = target.geometry[..., 2].isfinite()
        eq = parts.equilibrium + 0.05 * gauge.masked_fill(~valid, 0).sum() / denom.equilibrium.clamp_min(
            1
        )
        # Same full effective batch denominator under any microbatch partition.
        rough = pred.diagnostics.roughness
        power = (
            rough * target.forecast.isfinite().sum((1, 2, 3))
        ).sum() / denom.forecast.sum().clamp_min(1)
        return loss.Parts(parts.forecast + 1e-4 * power, parts.evicted, eq)
