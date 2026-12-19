"""E1 optimization and exact-resume state. No model selection or implicit run schedule."""

import math
import os
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .data import CONTROLS, FIELDS, STATIC
from .exports import PIN, digest
from .model import rollout_loss


def contract(model, scales, *, revision, settings):
    """Include heads explicitly: changing their number need not change weight shapes."""

    def transform(t):
        return {"mean": t.mean.tolist(), "std": t.std.tolist(), "constant": t.constant.tolist()}

    return {
        "schema": 1,
        "revision": revision,
        "split": PIN,
        "panel": scales.panel,
        "inputs": scales.markers,
        "field_order": FIELDS,
        "history": model.history,
        "static": tuple(STATIC.items()),
        "controls": CONTROLS,
        "model": {
            "grid": model.grid,
            "width": model.encoder.out_features,
            "heads": model.blocks[0].time.heads,
            "depth": len(model.blocks),
            **({"variant": model.variant} if hasattr(model, "variant") else {}),
        },
        "transforms": {
            k: transform(getattr(scales, k)) for k in ("fields", "geometry", "controls")
        },
        "settings": settings,
    }


def update(model, optimizer, batch, *, bf16=False, recompute=False):
    """One full-batch update. Abort rather than masking invalid elements or gradients."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=batch[0].device.type, dtype=torch.bfloat16, enabled=bf16):
        loss = rollout_loss(model, *batch, recompute=recompute)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite rollout loss")
    loss.backward()
    norms = torch.stack([p.grad.norm() for p in model.parameters() if p.requires_grad])
    norm = torch.linalg.vector_norm(norms).item()
    if not math.isfinite(norm):
        raise FloatingPointError("Nonfinite gradients")
    optimizer.step()
    return loss.item(), norm


def save(path, *, model, optimizer, scheduler, rng, step, identity):
    """Publish a new immutable checkpoint at an update boundary. Return its SHA-256."""
    device = next(model.parameters()).device
    state = {
        "identity": identity,
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "sampler": rng.bit_generator.state,
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        torch.save(state, tmp)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)
    return digest(path)


def resume(path, sha256, *, model, optimizer, scheduler, rng, identity):
    """Load only a caller-pinned checkpoint of the same experiment and hardware class."""
    if digest(path) != sha256:
        raise ValueError("Checkpoint checksum mismatch")
    state = torch.load(path, weights_only=True, map_location="cpu")
    device = next(model.parameters()).device
    if state["identity"] != identity or (state["cuda"] is not None) != (device.type == "cuda"):
        raise ValueError("Incompatible checkpoint")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    rng.bit_generator.state = state["sampler"]
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    return state["step"]


def tensors(batch, device):
    return tuple(torch.from_numpy(np.ascontiguousarray(x)).to(device) for x in batch)
