"""Geometry from predicted flux only; dimensionless state units, SI lengths and seconds."""

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F

CELLS = 64
DT = 0.005
EV = 1.602176634e-19
N0, T0 = 2e19, 500.0
U0 = 1.5 * EV * N0 * T0
DR, DZ = 0.03, 0.0625


def poloidal(field):
    """R B_R and R B_Z use the same commuting differences as cylindrical divergence."""
    r = torch.linspace(0.06, 1.98, 65, dtype=field.dtype, device=field.device)
    dz, dr = torch.gradient(field, spacing=(DZ, DR), dim=(-2, -1))
    return -dz / r, dr / r


def sample(field, r, z, *, mode="bilinear"):
    """[B,65,65] at [B,points] in metres, with constant extension at grid edges."""
    xy = torch.stack(((r - 1.02) / 0.96, z / 2), -1)
    return F.grid_sample(
        field[:, None], xy[:, None], mode=mode, padding_mode="border", align_corners=True
    )[:, 0, 0]


def consistency(field, geometry, scales):
    """Gauge and stationarity at the *predicted* axis. Returns one loss per prefix."""
    psi = field.flatten(0, 1)
    r, z, _ = geometry.flatten(0, 1).split(1, -1)
    br, bz = poloidal(psi)
    values = (sample(psi, r, z), r * sample(br, r, z), r * sample(bz, r, z))
    return (torch.cat(values, -1) / scales).square().mean(-1).view(geometry.shape[:-1])


class Surface(NamedTuple):
    rho: torch.Tensor
    branch: torch.Tensor
    inside: torch.Tensor
    confidence: torch.Tensor


@torch.no_grad()
def confined(field, geometry):
    """Conservative closed-component certificate on the released mesh.

    Require saturation of an eight-connected flood from the axis below the signed
    boundary level, separated from every grid edge. Diagonal leaks reject rather
    than certify a marginal separatrix. Offline scoring still extracts contours.
    """
    r, z, span = geometry.split(1, -1)
    center = sample(field, r, z)
    gap = span - center
    good = (
        (span.abs() > 0.002)
        & (center.abs() < 0.15 * span.abs())
        & (r > 0.06)
        & (r < 1.98)
        & (z.abs() < 2)
        & torch.isfinite(geometry).all(1, keepdim=True)
        & torch.isfinite(field).all((1, 2))[:, None]
    )
    norm = (field - center[..., None]) / torch.where(good, gap, 1)[..., None]
    norm = torch.where(good[..., None], norm, 2.0)
    idx = torch.arange(65, device=field.device)
    row = idx == ((z + 2) / DZ).round()
    col = idx == ((r - 0.06) / DR).round()
    seed = row[:, :, None] & col[:, None, :]
    inner = (norm < 1).to(field.dtype)
    component = seed * inner
    for _ in range(48):
        before = component
        component = F.max_pool2d(before[:, None], 3, 1, 1)[:, 0] * inner
    border = (idx == 0) | (idx == 64)
    leak = ((component != before) | (component.bool() & (border[:, None] | border))).any((1, 2))
    valid = good[:, 0] & ~leak & (component.sum((1, 2)) >= 16)
    quality = (1 - center.abs() / (0.15 * span.abs()).clamp_min(1e-6)).clamp(0, 1)
    return norm, component, torch.where(valid[:, None], quality, 0.0)


@torch.no_grad()
def surfaces(field, geometry, radii, height):
    b, t = field.shape[:2]
    g = geometry.flatten(0, 1)
    norm, component, confidence = confined(field.flatten(0, 1), g)
    r = radii[:, None].expand(-1, t, -1).flatten(0, 1)
    z = height[:, None, None].expand(b, t, r.shape[-1]).flatten(0, 1)
    psi = sample(norm, r, z)
    inside = (
        (sample(component, r, z, mode="nearest") > 0)
        & (confidence > 0)
        & (psi >= -0.02)
        & (psi <= 1)
        & (r >= 0.06)
        & (r <= 1.98)
    )
    rho = psi.clamp(0, 1).sqrt()
    branch = (r - g[:, :1]).sign()
    return Surface(*(v.view(b, t, -1) for v in (rho, branch, inside, confidence))), norm.view(
        b, t, 65, 65
    )[:, -1]


@torch.no_grad()
def shells(norm, axis):
    """Invert first crossings on 64 rays. Revolve triangular sectors with exact centroid R.

    Require nested, star-shaped surfaces; reject missing crossings, significant
    folds before the LCFS and nonpositive volume increments. Never repair invalid
    volumes for use in a forecast.
    """
    b = len(norm)
    r, z = axis.unbind(-1)
    lookup = {"device": norm.device, "dtype": norm.dtype}
    angles = torch.arange(64, **lookup) * (2 * math.pi / 64)
    dr, dz = angles.cos(), angles.sin()
    radii = torch.linspace(0, 2.4, 129, **lookup)
    rr = r[:, None, None] + dr[:, None] * radii
    zz = z[:, None, None] + dz[:, None] * radii
    profile = sample(norm, rr.flatten(1), zz.flatten(1)).reshape_as(rr)
    running = profile.cummax(-1).values
    folded = ((running - profile > 0.04) & (running < 1)).any((1, 2))
    levels = torch.linspace(1 / CELLS, 1, CELLS, **lookup).square().expand(b, 64, -1).contiguous()
    hi = torch.searchsorted(running, levels).clamp(1, 128)
    lo = hi - 1
    a = running.gather(-1, lo)
    frac = ((levels - a) / (running.gather(-1, hi) - a).clamp_min(1e-10)).clamp(0, 1)
    length = (lo + frac) * (2.4 / 128)
    x, y = length * dr[:, None], length * dz[:, None]
    x1, y1 = x.roll(-1, 1), y.roll(-1, 1)
    wedge = (x * y1 - y * x1) / 2
    cumulative = (2 * math.pi * (r[:, None, None] + (x + x1) / 3) * wedge).sum(1)
    volume = F.pad(cumulative, (1, 0)).diff()
    area = (2 * math.pi * (r[:, None, None] + (x + x1) / 2) * torch.hypot(x1 - x, y1 - y)).sum(1)
    valid = (
        ~folded
        & (running[:, :, -1] >= 1).all(1)
        & (volume > 1e-8).all(1)
        & (x[:, :, -1] + r[:, None] > 0.06).all(1)
        & (x[:, :, -1] + r[:, None] < 1.98).all(1)
        & ((y[:, :, -1] + z[:, None]).abs() < 2).all(1)
    )
    # Neutral placeholders solely for vectorized computation of the bypassed branch.
    return torch.where(valid[:, None], volume, 1.0), torch.where(valid[:, None], area, 0.0), valid


def positive(raw):
    """Scaled N/m³ and J/m³. Physical values are n*N0 and u*U0."""
    return F.softplus(raw) + 0.01


def observables(state):
    n, u = state.unbind(-1)
    return torch.stack((T0 * (u / n), N0 * n), -1)


def conduction(state, volume, area, chi):
    """Finite-volume normal gradient; A/distance ~ A²/ΔV. Returns internal Q/U0 in m³/s."""
    n, u = state.unbind(-1)
    density = 0.5 * (n[:, :-1] + n[:, 1:])
    metric = area[:, :-1].square() / (0.5 * (volume[:, :-1] + volume[:, 1:]))
    return -(2 / 3) * chi * (density * metric * (u / n).diff())[:, None]


class Trajectory(NamedTuple):
    inventory: torch.Tensor
    faces: torch.Tensor
    sources: torch.Tensor
    limiter: torch.Tensor


def advance(initial, faces, sources):
    """Right-face rates including edge, zero axis. All requested rates fixed before integration.

    A donor funds both outward transfers and sinks together, retaining at least
    20% each step. Limit a signed face once, not independently per recipient.
    """
    state = initial
    history = []
    for right, source in zip(faces.unbind(1), sources.unbind(1), strict=True):
        left = F.pad(right[:, :-1], (0, 0, 1, 0))
        demand = right.relu() + (-left).relu() + (-source).relu()
        factor = (0.8 * state / (DT * demand).clamp_min(1e-20)).clamp_max(1)
        neighbor = F.pad(factor[:, 1:], (0, 0, 0, 1), value=1)
        actual = right * torch.where(right >= 0, factor, neighbor)
        net = source * torch.where(source < 0, factor, 1.0)
        all_faces = F.pad(actual, (0, 0, 1, 0))
        state = state + DT * (net - all_faces.diff(dim=1))
        history.append((state, all_faces, net, factor))
    return Trajectory(*(torch.stack(v, 1) for v in zip(*history, strict=True)))
