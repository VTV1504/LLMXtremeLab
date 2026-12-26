"""Reuse the original GPT parameter layout and generation contract."""

from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from gpt_baseline.model import GPT, ModelConfig


@dataclass(frozen=True)
class Recurrence:
    rounds: int = 3
    prelude: int = 0
    core: int = 2
    coda: int = 0

    def __post_init__(self):
        for value in (self.rounds, self.prelude, self.core, self.coda):
            if type(value) is not int or value < 0:
                raise ValueError("Expected nonnegative integer counts")
        if not 1 <= self.rounds <= 4 or self.core < 1:
            raise ValueError("Expected 1..4 rounds and a nonempty core")

    @property
    def physical(self):
        return self.prelude + self.core + self.coda

    @property
    def effective(self):
        return self.prelude + self.core * self.rounds + self.coda


# Indices are one-based. Round zero denotes a block outside the core.
Observer = Callable[[int, int, int, Tensor, Tensor, Tensor | None], None]


class RecursiveGPT(GPT):
    def __init__(self, config: ModelConfig, recurrence: Recurrence = Recurrence()):
        if config.layers != recurrence.physical:
            raise ValueError("ModelConfig.layers must match the physical block count")
        super().__init__(config)
        self.recurrence = recurrence

    def forward(self, ids: Tensor, *, trace: Observer | None = None) -> Tensor:
        if ids.ndim != 2 or not 1 <= ids.size(1) <= self.config.context:
            raise ValueError("Expected [batch, length] within context")
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.dropout(self.token(ids) + self.position(positions))
        plan = self.recurrence
        call = 0
        for stage in range(plan.rounds + 2):
            if stage == 0:
                indices = range(plan.prelude)
            elif stage > plan.rounds:
                indices = range(plan.prelude + plan.core, plan.physical)
            else:
                indices = range(plan.prelude, plan.prelude + plan.core)
            in_core = 1 <= stage <= plan.rounds
            start = x.detach() if trace is not None and in_core else None
            for index in indices:
                before = x
                x = self.blocks[index](x)
                call += 1
                if trace is not None:
                    # Pass independent snapshots only to the optional observer.
                    end = start is not None and index == indices.stop - 1
                    trace(stage if in_core else 0, index + 1, call,
                          before.detach().clone(), x.detach().clone(),
                          start.clone() if end else None)
        return F.linear(self.norm(x), self.token.weight)
