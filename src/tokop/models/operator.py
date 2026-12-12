"""Ten-step diagnostic forecast. Inputs exclude labels, split metadata and shot identity."""

import torch
import torch.nn.functional as F
from torch import nn

WIDTH = 32
MODES = {"pointwise": 0, "fno1": 1, "fno4": 4, "fno": 12, "fno24": 24}
ABLATIONS = ("dilated", "smooth", "pointwise", "fno1", "fno4", "fno24")


def smooth_inputs(x, mask):
    """Fixed 12-mode Fejér filter. Reflect edges and normalize by observed mass."""
    n = x.size(1)
    both = torch.cat((x * mask, mask), -1)
    # Even extension makes this a cosine low-pass, without edge-to-edge wrap.
    signal = torch.cat((both, both.flip(1)), 1)
    freq = torch.fft.rfft(signal, dim=1)[:, :12]
    weights = 1 - torch.arange(12, device=x.device, dtype=x.dtype) / 12
    filtered = torch.fft.irfft(freq * weights[None, :, None], n=2 * n, dim=1)[:, :n]
    value, mass = filtered.chunk(2, -1)
    return mask * value / mass.clamp_min(1e-6)


class Local(nn.Module):
    """Three-point nonperiodic stencil, conditioned on position via the lift."""

    def __init__(self, dilation=1):
        super().__init__()
        self.stencil = nn.Conv1d(
            WIDTH, 192, 3, padding=dilation, dilation=dilation, padding_mode="replicate"
        )
        self.project = nn.Linear(192, WIDTH)

    def forward(self, x):
        mixed = self.stencil(x.transpose(1, 2)).transpose(1, 2)
        return F.gelu(x + self.project(F.gelu(mixed)))


class Fourier(nn.Module):
    def __init__(self, modes=12):
        super().__init__()
        self.pointwise = nn.Linear(WIDTH, WIDTH)
        self.modes = modes
        if modes:
            self.spectral = nn.Parameter(torch.randn(modes, WIDTH, WIDTH, 2) / WIDTH**0.5)

    def forward(self, x):
        if not self.modes:
            return F.gelu(self.pointwise(x))
        padded = F.pad(x.transpose(1, 2), (8, 8), mode="reflect").transpose(1, 2)
        spectrum = torch.fft.rfft(padded, dim=1)
        low = torch.einsum(
            "bmi,mio->bmo", spectrum[:, : self.modes], torch.view_as_complex(self.spectral)
        )
        # irfft zero-pads omitted modes given explicit n.
        mixed = torch.fft.irfft(low, n=padded.shape[1], dim=1)[:, 8:-8]
        return F.gelu(self.pointwise(x) + mixed)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, WIDTH * 3)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.bias = nn.Parameter(torch.zeros(239))
        self.ff = nn.Sequential(nn.Linear(WIDTH, 320), nn.GELU(), nn.Linear(320, WIDTH))

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, -1)
        idx = torch.arange(x.size(1), device=x.device)
        bias = self.bias[idx[:, None] - idx[None, :] + 119]
        # Uniform integration measure. One head.
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.out(mixed)
        return F.gelu(x + self.ff(x))


class Step(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.controls = nn.Sequential(nn.Linear(20 * 8, 16), nn.GELU())
        self.lift = nn.Linear(2 + 2 + 1 + 32, WIDTH)
        if kind in MODES:
            self.mix = nn.Sequential(*(Fourier(MODES[kind]) for _ in range(4)))
        elif kind == "dilated":
            self.mix = nn.Sequential(*(Local(d) for d in (1, 2, 4, 8)))
        else:
            block = {"local": Local, "smooth": Local, "attention": Attention}[kind]
            self.mix = nn.Sequential(*(block() for _ in range(4)))

    def encode(self, trace):
        segments = self.controls(trace.reshape(-1, 11, 20 * 8))
        history = segments[:, :1].expand(-1, 10, -1)
        return torch.cat((history, segments[:, 1:]), -1)

    def forward(self, x, mask, coord, u):
        lifted = torch.cat((x, mask, coord[..., None], u[:, None].expand(-1, x.size(1), -1)), -1)
        return self.mix(self.lift(lifted))


def interpolation(src, dst):
    """Piecewise-linear weights on increasing grids with identical endpoints."""
    right = torch.searchsorted(src.contiguous(), dst.contiguous()).clamp(1, src.size(1) - 1)
    left = right - 1
    lo = src.gather(1, left)
    frac = (dst - lo) / (src.gather(1, right) - lo)

    def apply(values):
        shape = (*left.shape, values.size(-1))
        a = values.gather(1, left[..., None].expand(shape))
        b = values.gather(1, right[..., None].expand(shape))
        return torch.lerp(a, b, frac[..., None])

    return apply


class Operator(nn.Module):
    def __init__(self, kind="local"):
        super().__init__()
        self.smooth = kind == "smooth"
        self.step = Step(kind)
        self.change = nn.Linear(WIDTH, 2)
        nn.init.zeros_(self.change.bias)

    def forward(self, initial, mask, trace, coords):
        # Same grid and projection for every mixer. Only interpolate inputs and predicted changes.
        if self.smooth:
            initial = smooth_inputs(initial, mask)
        native = (coords - coords[:, :1]) / (coords[:, -1:] - coords[:, :1])
        grid = torch.linspace(0, 1, 120, device=coords.device, dtype=coords.dtype).expand_as(coords)
        lift, observe = interpolation(native, grid), interpolation(grid, native)
        start, confidence = lift(initial), lift(mask)
        x, forecasts = start, []
        for u in self.step.encode(trace).unbind(1):
            x = x + self.change(self.step(x, confidence, grid, u))
            forecasts.append(initial + observe(x - start))
        return torch.stack(forecasts, 1)
