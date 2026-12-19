"""E2 spatial alternatives. Tensor order is [B,T,X,Y,Z,D]; never transform time."""

import math
from itertools import product

import torch
from torch import nn
from torch.nn import functional as F

from .model import AxisAttention

PATCH_GRID = (18, 12, 8)
CLOSED = 6


def weights(*shape, complex_pair=False):
    # Real FP32 parameters also for spectral matrices: optimizer state and norms use
    # the same real-scalar convention as the baseline. Each complex part gets half variance.
    bound = math.sqrt((3 if complex_pair else 6) / sum(shape[-2:]))
    return nn.Parameter(
        torch.empty(*shape, *((2,) if complex_pair else ())).uniform_(-bound, bound)
    )


def modes():
    """DC and 63 low-frequency conjugate pairs, excluding all Nyquist planes."""
    waves = product(*(range(1 - n // 2, n // 2) for n in PATCH_GRID))
    half = (k for k in waves if k > (0, 0, 0))
    chosen = sorted(half, key=lambda k: (sum(i * i for i in k), k))[:63]
    return [(0, 0, 0), *chosen]


class Fourier(nn.Module):
    """FNO-T: 32 latent channels, one independent map per retained wavevector."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(192)
        self.down = nn.Linear(192, 32, bias=False)
        self.up = nn.Linear(32, 192, bias=False)
        self.dc = weights(32, 32)
        self.maps = weights(63, 32, 32, complex_pair=True)
        nx, ny, nz = PATCH_GRID
        index = [((i % nx) * ny + j % ny) * nz + k % nz for i, j, k in modes()]
        self.register_buffer("index", torch.tensor(index), persistent=False)

    def mix(self, x):
        spectrum = torch.fft.fftn(x.float(), dim=(2, 3, 4), norm="ortho").flatten(2, 4)
        coeff = spectrum.index_select(2, self.index)
        with torch.autocast(device_type=x.device.type, enabled=False):
            dc = (coeff[:, :, :1].real @ self.dc).to(spectrum.dtype)
            pairs = torch.einsum(
                "btki,kio->btko", coeff[:, :, 1:], torch.view_as_complex(self.maps)
            )
        # Re(ifft(2*A)) equals the inverse of A plus its conjugate reflection.
        values = torch.cat((dc, 2 * pairs), dim=2)
        out = torch.zeros_like(spectrum).index_copy_(2, self.index, values)
        return torch.fft.ifftn(out.unflatten(2, PATCH_GRID), dim=(2, 3, 4), norm="ortho").real

    def forward(self, x):
        return x + self.up(self.mix(self.down(self.norm(x))))


class AdaptiveFourier(nn.Module):
    """AFNO-T: four shared complex MLPs, all bins of a 3D real FFT."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(192)
        self.expand = weights(4, 48, 192, complex_pair=True)
        self.reduce = weights(4, 192, 48, complex_pair=True)

    def forward(self, x):
        spec = torch.fft.rfftn(self.norm(x).float(), dim=(2, 3, 4), norm="ortho")
        channels = spec.unflatten(-1, (4, 48))
        hidden = torch.einsum("...gi,gio->...go", channels, torch.view_as_complex(self.expand))
        hidden = torch.view_as_complex(F.gelu(torch.view_as_real(hidden)))
        out = torch.einsum("...gi,gio->...go", hidden, torch.view_as_complex(self.reduce))
        # irfftn projects the DC and Nyquist planes onto their Hermitian part.
        y = torch.fft.irfftn(out.flatten(-2), s=PATCH_GRID, dim=(2, 3, 4), norm="ortho")
        return x + y


class Local(nn.Module):
    """Same initial attention weights as Axial-T. No cyclic neighbor shortcuts."""

    def __init__(self, block):
        super().__init__()
        self.attention = block.spatial
        self.norms = block.norms[:3]
        for i, n in enumerate(PATCH_GRID):
            p = torch.arange(n)
            self.register_buffer(f"mask{i}", (p[:, None] - p).abs() <= 1, persistent=False)

    def forward(self, x):
        for i, norm in enumerate(self.norms):
            x = x + self.attention(norm(x), i + 2, mask=getattr(self, f"mask{i}"))
        return x


def shift_periods(offset_m):
    """f(y,z+2π) = f(y+Δ,z), in periods of the simulation's y coordinate.

    In the TCV input deck phi = -q0*y/r0 - alpha(r,z,0). The change in alpha
    over one poloidal circuit is -2πq. One full toroidal turn spans three periods.
    """
    axis, lcfs, shift = 0.8727315068, 1.0968432365089495, 0.2
    a = (axis - math.sqrt(axis * (axis - 2 * shift * (lcfs - axis)))) / shift
    q = 1.2 + 1.4 * ((a + offset_m) / a) ** 2
    return (-3 * q) % 1


def phases(periods, n):
    k = torch.arange(n // 2 + 1, device=periods.device)
    theta = 2 * math.pi * periods[:, None] * k
    # The Nyquist singleton on an even real grid cannot carry a sine component.
    return torch.complex(theta.cos(), theta.sin() * (2 * k != n)).to(torch.complex64)


def translate(plane, phase):
    """Translate each closed radial row of [B,T,X,Y,D] by a different offset."""
    n = plane.size(3)
    spec = torch.fft.rfft(plane.float(), dim=3)
    return torch.fft.irfft(spec * phase[..., None], n=n, dim=3).to(plane.dtype)


class ParallelAttention(AxisAttention):
    """One extra key/value for each closed endpoint, none for the SOL."""

    def __init__(self, *, shifted, channels=96):
        super().__init__(channels, channels // 16)
        radii = (torch.arange(CLOSED, dtype=torch.float64) + 0.5) * (0.12 / PATCH_GRID[0]) - 0.04
        offsets = shift_periods(radii) if shifted else torch.zeros_like(radii)
        self.register_buffer("phase", phases(offsets, PATCH_GRID[1]), persistent=False)
        n = PATCH_GRID[2]
        allowed = torch.ones(n, n + 2, dtype=torch.bool)
        allowed[:, n:] = False
        allowed[0, n] = allowed[-1, n + 1] = True
        self.register_buffer("allowed", allowed, persistent=False)

    def halos(self, x):
        closed = x[:, :, :CLOSED]
        lower = translate(closed[..., -1, :], self.phase.conj())
        upper = translate(closed[..., 0, :], self.phase)
        return torch.stack((lower, upper), dim=-2)

    def forward(self, x):
        closed = x[:, :, :CLOSED]
        extended = torch.cat((closed, self.halos(x)), dim=-2)
        q, k, v = self.qkv(extended).reshape(-1, 10, 3, self.heads, 16).permute(2, 0, 3, 1, 4)
        result = F.scaled_dot_product_attention(q[:, :, :8], k, v, attn_mask=self.allowed)
        left = self.out(result.transpose(1, 2).reshape(closed.shape))
        right = super().forward(x[:, :, CLOSED:], 4)
        return torch.cat((left, right), dim=2)


class Binormal(nn.Module):
    """Per-bin real/complex maps. All 12 real degrees of freedom are used."""

    def __init__(self, channels=96):
        super().__init__()
        if channels <= 0 or channels % 32:
            raise ValueError("Expected complete 32-channel Fourier groups")
        self.groups = channels // 32
        self.ends = weights(2, self.groups, 32, 32)
        self.middle = weights(5, self.groups, 32, 32, complex_pair=True)

    def forward(self, x):
        spec = torch.fft.rfft(x.float(), dim=3, norm="ortho").unflatten(-1, (self.groups, 32))
        ends = self.ends.to(spec.dtype)
        maps = torch.cat((ends[:1], torch.view_as_complex(self.middle), ends[1:]))
        out = torch.einsum("btxkzgi,kgio->btxkzgo", spec, maps)
        return torch.fft.irfft(out.flatten(-2), n=12, dim=3, norm="ortho")


class FieldAligned(nn.Module):
    def __init__(self, *, shifted, width=192):
        super().__init__()
        if width <= 0 or width % 32:
            raise ValueError("Expected a multiple of 32 for FAFT width")
        # Round half-width up to a complete Fourier group (XL: 544 → 288).
        channels = ((width + 63) // 64) * 32
        self.down = nn.Linear(width, channels, bias=False)
        self.up = nn.Linear(channels, width, bias=False)
        self.norms = nn.ModuleList(nn.LayerNorm(channels) for _ in range(3))
        self.radial = AxisAttention(channels, channels // 16)
        self.binormal = Binormal(channels)
        self.parallel = ParallelAttention(shifted=shifted, channels=channels)

    def forward(self, x):
        y = self.down(x)
        y = y + self.radial(self.norms[0](y), 2)
        y = y + self.binormal(self.norms[1](y))
        y = y + self.parallel(self.norms[2](y))
        return x + self.up(y)


class SpatialAblation(nn.Module):
    """Reuse actual E1 initialization for the temporal and MLP paths."""

    def __init__(self, block, variant):
        super().__init__()
        if variant == "local":
            self.mix = Local(block)
        elif variant == "fno":
            self.mix = Fourier()
        elif variant == "afno":
            self.mix = AdaptiveFourier()
        elif variant in ("faft", "faft-zero"):
            self.mix = FieldAligned(shifted=variant == "faft", width=block.time.out.out_features)
        else:
            raise ValueError("Unknown spatial ablation")
        self.time = block.time
        self.mlp = block.mlp
        self.norms = block.norms[3:]

    def forward(self, x):
        x = self.mix(x)
        x = x + self.time(self.norms[0](x), 1)
        return x + self.mlp(self.norms[1](x))
