"""Read-only training diagnostics and deterministic fixed-probe observations."""

import torch
from torch.nn import functional as F


@torch.no_grad()
def block_gradients(model):
    return [torch.linalg.vector_norm(torch.stack(
        [p.grad.norm() for p in block.parameters()])).item() for block in model.blocks]


@torch.inference_mode()
def activations(model, probe):
    results, handles = [], []

    def record(module, inputs, output):
        x = inputs[0]
        change = output - x
        x_norm = x.norm(dim=-1)
        y_norm = output.norm(dim=-1)
        results.append({
            "input_l2": x_norm.mean().item(),
            "output_l2": y_norm.mean().item(),
            "max_output_l2": y_norm.max().item(),
            "residual_ratio": (change.norm() / x.norm().clamp_min(1e-12)).item(),
            "relative_change": (change.norm(dim=-1) / x_norm.clamp_min(1e-12)).mean().item(),
            "cosine": F.cosine_similarity(x, output, dim=-1, eps=1e-12).mean().item(),
        })

    was_training = model.training
    try:
        model.eval()
        handles = [block.register_forward_hook(record) for block in model.blocks]
        model(probe)
    finally:
        for hook in handles:
            hook.remove()
        model.train(was_training)
    return results
