"""A causal, pre-normalized Transformer for next-byte prediction."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


VOCAB_SIZE = 256


@dataclass(frozen=True)
class ModelConfig:
    context: int
    width: int
    heads: int
    layers: int
    dropout: float

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in
               (self.context, self.width, self.heads, self.layers)):
            raise ValueError("Model dimensions must be positive integers")
        if self.width % self.heads or not 0 <= self.dropout < 1:
            raise ValueError("Invalid head size or dropout")


class CausalAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.heads = config.heads
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.proj = nn.Linear(config.width, config.width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, width = x.shape
        q, k, v = (
            part.view(batch, length, self.heads, width // self.heads).transpose(1, 2)
            for part in self.qkv(x).chunk(3, dim=-1)
        )
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        return self.proj(y.transpose(1, 2).reshape(batch, length, width))


class Block(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        width = config.width
        self.norm1 = nn.LayerNorm(width)
        self.attn = CausalAttention(config)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width, bias=False),
            nn.GELU(),
            nn.Linear(4 * width, width, bias=False),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.dropout(self.attn(self.norm1(x)))
        return x + self.dropout(self.mlp(self.norm2(x)))


class GPT(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token = nn.Embedding(VOCAB_SIZE, config.width)
        self.position = nn.Embedding(config.context, config.width)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.Sequential(*(Block(config) for _ in range(config.layers)))
        self.norm = nn.LayerNorm(config.width)
        self.apply(self._init_weights)
        for block in self.blocks:
            for projection in (block.attn.proj, block.mlp[-1]):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * config.layers))

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, ids: Tensor) -> Tensor:
        if ids.ndim != 2 or not 1 <= ids.size(1) <= self.config.context:
            raise ValueError("Expected [batch, length] within context")
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.dropout(self.token(ids) + self.position(positions))
        # Share only the input embedding and output classifier.
        return F.linear(self.norm(self.blocks(x)), self.token.weight)

    @torch.inference_mode()
    def generate(self, ids: Tensor, count: int, temperature: float = 1.0) -> Tensor:
        if self.training:
            raise ValueError("Call eval() before generation")
        if count < 0 or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Invalid count or temperature")
        for _ in range(count):
            logits = self(ids[:, -self.config.context:])[:, -1]
            if temperature == 0:
                token = logits.argmax(-1, keepdim=True)
            else:
                token = torch.multinomial((logits / temperature).softmax(-1), 1)
            ids = torch.cat((ids, token), dim=1)
        return ids
