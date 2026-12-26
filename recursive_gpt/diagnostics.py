"""Read-only summaries of block transitions and per-use gradients."""

from itertools import combinations

import torch
from torch import Tensor

EPS = 1e-12


def transition(x: Tensor, y: Tensor, per_token=False):
    """Reduce features first. Optional token arrays are indexed by sample, time."""
    nx, ny = x.norm(dim=-1), y.norm(dim=-1)
    change = (y - x).norm(dim=-1)
    valid = (nx > 0) & (ny > 0)
    cosine = ((x * y).sum(-1) / torch.where(valid, nx * ny, 1.)).clamp(-1, 1)
    fields = {"input_norm": nx, "output_norm": ny, "update_norm": change,
              "ratio": change / (nx + EPS)}
    finite = torch.isfinite(x).all(-1) & torch.isfinite(y).all(-1)
    for values in (*fields.values(), cosine):
        finite &= torch.isfinite(values)
    result = {"finite": bool(finite.all()), "nonfinite": int((~finite).sum()),
              "zero_input": int((nx == 0).sum()), "zero_output": int((ny == 0).sum())}
    for name, values in {**fields, "cosine": cosine}.items():
        mask = finite & valid if name == "cosine" else finite
        result[name] = values[mask].mean().item() if mask.any() else None
        if per_token:
            result.setdefault("tokens", {})[name] = [
                [float(v) if ok else None for v, ok in zip(row, flags)]
                for row, flags in zip(values.tolist(), mask.tolist())]
    return result


class Trace:
    """Allocate one collector per forward. No module hooks or live graph references."""

    def __init__(self, per_token=False):
        self.per_token = per_token
        self.blocks = []
        self.rounds = []

    @torch.no_grad()
    def __call__(self, round_id, physical, effective, x, y, start):
        ids = {"round": round_id, "physical": physical, "effective": effective}
        self.blocks.append({**ids, **transition(x, y, self.per_token)})
        if start is not None:
            self.rounds.append({**ids, **transition(start, y, self.per_token)})


@torch.no_grad()
def interference(gradients: list[Tensor]):
    """Use one flat vector per occurrence of the same parameter group."""
    if not gradients:
        raise ValueError("At least one gradient is required")
    vectors = torch.stack([g.flatten() for g in gradients])
    norms = vectors.norm(dim=1)
    total = vectors.sum(0).norm()
    if not torch.isfinite(norms).all() or not torch.isfinite(total):
        raise ValueError("Nonfinite gradient norm")
    pairs = {}
    for i, j in combinations(range(len(gradients)), 2):
        denom = norms[i] * norms[j]
        pairs[f"{i+1},{j+1}"] = (
            (vectors[i].dot(vectors[j]) / denom).clamp(-1, 1).item() if denom > 0 else None)
    return {"norms": norms.tolist(), "sum_norm": total.item(),
            "alignment": (total / (norms.sum() + EPS)).item(),
            "zero_norms": int((norms == 0).sum()), "cosines": pairs}
