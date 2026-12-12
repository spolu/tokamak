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

    def __init__(self, dilation=1, width=WIDTH):
        super().__init__()
        self.stencil = nn.Conv1d(
            width, 6 * width, 3, padding=dilation, dilation=dilation, padding_mode="replicate"
        )
        self.project = nn.Linear(6 * width, width)

    def forward(self, x):
        mixed = self.stencil(x.transpose(1, 2)).transpose(1, 2)
        return F.gelu(x + self.project(F.gelu(mixed)))


class Fourier(nn.Module):
    def __init__(self, modes=12, width=WIDTH):
        super().__init__()
        if type(modes) is not int or not 0 <= modes <= 69:
            raise ValueError("Expected 0–69 modes for a 136-cell real FFT")
        self.pointwise = nn.Linear(width, width)
        self.modes = modes
        if modes:
            self.spectral = nn.Parameter(torch.randn(modes, width, width, 2) / width**0.5)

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
    def __init__(self, width=WIDTH):
        super().__init__()
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.bias = nn.Parameter(torch.zeros(239))
        self.ff = nn.Sequential(nn.Linear(width, 10 * width), nn.GELU(), nn.Linear(10 * width, width))

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, -1)
        idx = torch.arange(x.size(1), device=x.device)
        bias = self.bias[idx[:, None] - idx[None, :] + 119]
        # Uniform integration measure. One head.
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.out(mixed)
        return F.gelu(x + self.ff(x))


class Step(nn.Module):
    def __init__(self, kind, width=WIDTH, depth=4, modes=None):
        super().__init__()
        if modes is not None and kind != "fno":
            raise ValueError("Only fno accepts an explicit mode count")
        self.controls = nn.Sequential(nn.Linear(20 * 8, 16), nn.GELU())
        self.lift = nn.Linear(2 + 2 + 1 + 32, width)
        if kind in MODES:
            n = MODES[kind] if modes is None else modes
            self.mix = nn.Sequential(*(Fourier(n, width) for _ in range(depth)))
        elif kind == "dilated":
            self.mix = nn.Sequential(*(Local(2**i, width) for i in range(depth)))
        else:
            block = {"local": Local, "smooth": Local, "attention": Attention}[kind]
            self.mix = nn.Sequential(*(block(width=width) for _ in range(depth)))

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
    def __init__(self, kind="local", *, width=WIDTH, depth=4, modes=None):
        super().__init__()
        if (
            type(width) is not int
            or type(depth) is not int
            or not (1 <= width <= 512 and 1 <= depth <= 16)
        ):
            raise ValueError("Expected width 1–512 and depth 1–16")
        self.smooth = kind == "smooth"
        self.step = Step(kind, width, depth, modes)
        self.change = nn.Linear(width, 2)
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
