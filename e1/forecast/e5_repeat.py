"""Deterministic deep-network policy and diagnostics for the two untimed replay steps."""

import hashlib
import os
from contextlib import ExitStack

import torch
import torch.distributed as dist

ENV = {
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "NCCL_ALGO": "Ring",
    "NCCL_PROTO": "Simple",
    "NCCL_NVLS_ENABLE": "0",
    "NCCL_COLLNET_ENABLE": "0",
}
CHECKS = (
    "weights_before",
    "optimizer_before",
    "prediction",
    "local_gradient",
    "reduced_gradient",
    "optimizer_after",
    "weights_after",
)


def policy():
    return {
        **ENV,
        "strict_algorithms": True,
        "cudnn_sdp": True,
        "fill_uninitialized_memory": False,
    }


def configure():
    """The launcher sets library choices before import, identically in probe and fit."""
    if any(os.environ.get(key) != value for key, value in ENV.items()):
        raise RuntimeError("Wrong deterministic worker environment")
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Permit the native Hopper attention backend under strict determinism. The
    # sampler, parameter initializers and collectives fully overwrite empty buffers.
    torch.backends.cuda.enable_cudnn_sdp(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    if (
        not torch.are_deterministic_algorithms_enabled()
        or torch.is_deterministic_algorithms_warn_only_enabled()
        or not torch.backends.cuda.cudnn_sdp_enabled()
        or torch.utils.deterministic.fill_uninitialized_memory
    ):
        raise RuntimeError("Deterministic algorithms unavailable")


def digest(values):
    """Fingerprint tensors including shape/dtype and optimizer scalar settings, not storage IDs."""
    h = hashlib.sha256()

    def add(x):
        if isinstance(x, torch.Tensor):
            h.update(f"{x.dtype}:{tuple(x.shape)}:".encode())
            h.update(x.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy())
        elif isinstance(x, dict):
            h.update(b"{")
            for k in sorted(x):
                add(k)
                add(x[k])
            h.update(b"}")
        elif isinstance(x, (list, tuple)):
            h.update(b"[")
            for item in x:
                add(item)
            h.update(b"]")
        elif x is None or isinstance(x, (bool, float, int, str)):
            h.update(repr(x).encode() + b";")
        else:
            raise TypeError(f"Unsupported probe value: {type(x)}")

    add(values)
    return h.hexdigest()


def trace(step, model, opt):
    """Observe an ordinary step. Hooks copy values only; never replace or reduce a gradient."""
    params = dict(model.named_parameters())
    before = digest(model.state_dict())
    optimizer = digest(opt.state_dict())
    local = {}
    predictions = []

    def save(name, value):
        if name in local:
            raise RuntimeError("Repeated gradient in one-step probe")
        local[name] = value.detach().clone()

    def observe(module, args, output):
        predictions.append(output.detach().clone())

    with ExitStack() as stack:
        stack.enter_context(model.register_forward_hook(observe))
        for name, p in params.items():
            stack.enter_context(p.register_hook(lambda g, name=name: save(name, g)))
        result = step()
    if local.keys() != params.keys() or len(predictions) != 1:
        raise RuntimeError("Incomplete restart diagnostics")
    return result, {
        "weights_before": before,
        "optimizer_before": optimizer,
        "prediction": digest(predictions[0]),
        "local_gradient": digest(local),
        "reduced_gradient": digest({name: p.grad for name, p in params.items()}),
        "optimizer_after": digest(opt.state_dict()),
        "weights_after": digest(model.state_dict()),
    }


def compare(original, replay, world):
    """Return mismatching ranks only. The existing parameter and scalar checks still apply."""
    if set(original) != set(CHECKS) or set(replay) != set(CHECKS):
        raise ValueError("Missing restart stage")
    parts = [None] * world
    dist.all_gather_object(parts, [k for k in CHECKS if original[k] != replay[k]])
    return {k: [i for i, bad in enumerate(parts) if k in bad] for k in CHECKS}
