"""Reproducible CPU training, evaluation and checkpoint handling."""

import hashlib
import json
import math
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil
import torch
from torch.nn import functional as F

from . import data
from .model import GPT, ModelConfig, VOCAB_SIZE


@dataclass(frozen=True)
class RunConfig:
    model: ModelConfig
    seed: int
    threads: int
    steps: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    clip_norm: float

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in
               (self.threads, self.steps, self.batch_size)):
            raise ValueError("Threads, steps and batch size must be positive integers")
        if not (0 < self.learning_rate < math.inf and 0 <= self.weight_decay < math.inf
                and 0 < self.clip_norm < math.inf):
            raise ValueError("Invalid optimizer settings")

    @classmethod
    def parse(cls, values: dict):
        return cls(**{**values, "model": ModelConfig(**values["model"])})


def setup(config: RunConfig):
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config.seed)


def environment():
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "psutil": psutil.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "threads": torch.get_num_threads(),
        "device": "cpu",
        "precision": "float32",
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
    }


def save_json(path: Path, payload: dict):
    content = json.dumps(payload, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(content + "\n")
    print(content)


@torch.inference_mode()
def evaluate(model: GPT, tokens: torch.Tensor, batch_size: int) -> dict:
    if len(tokens) < 2:
        raise ValueError("Validation requires at least two tokens")
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    try:
        for x, y in data.validation_batches(tokens, batch_size, model.config.context):
            logits = model(x).flatten(0, 1)
            total += F.cross_entropy(logits, y.reshape(-1), reduction="sum").item()
            count += y.numel()
    finally:
        model.train(was_training)
    loss = total / count
    return {"targets": count, "nats_per_byte": loss, "bits_per_byte": loss / math.log(2),
            "perplexity": math.exp(loss)}


def train(config: RunConfig, output: Path):
    setup(config)
    train_tokens, val_tokens = data.load_data()
    output.mkdir(parents=True, exist_ok=False)
    model = GPT(config.model)
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in model.parameters() if p.ndim >= 2],
          "weight_decay": config.weight_decay},
         {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0}],
        lr=config.learning_rate, betas=(0.9, 0.95)
    )
    rng = torch.Generator().manual_seed(config.seed)
    tokens = config.steps * config.batch_size * config.model.context
    started = time.perf_counter()
    before = evaluate(model, val_tokens, config.batch_size)
    print("Initial validation", before, flush=True)
    start = time.perf_counter()
    cpu_start = time.process_time()
    for step in range(1, config.steps + 1):
        x, y = data.sample_batch(train_tokens, config.batch_size, config.model.context, rng)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).reshape(-1, VOCAB_SIZE), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm, error_if_nonfinite=True)
        optimizer.step()
        if step % 50 == 0 or step == config.steps:
            print(f"Step {step}, batch loss {loss.item():.5f}", flush=True)
    elapsed = time.perf_counter() - start
    cpu_time = time.process_time() - cpu_start
    after = evaluate(model, val_tokens, config.batch_size)
    metrics = {
        "format": "gpt-phase1-v1",
        "config": asdict(config),
        "environment": environment(),
        "protocol": data.PROTOCOL,
        "corpus_sha256": data.SHA256,
        "train_bytes": len(train_tokens),
        "validation_bytes": len(val_tokens),
        "parameters": sum(p.numel() for p in model.parameters()),
        "weights_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "optimizer": "AdamW, betas=(0.9,0.95), constant LR, decay matrices only",
        "training_tokens": tokens,
        "train_wall_s": elapsed,
        "train_cpu_s": cpu_time,
        "train_tokens_s": tokens / elapsed,
        "train_and_validation_wall_s": time.perf_counter() - started,
        "validation_initial": before,
        "validation_final": after,
    }
    checkpoint = output / "model.pt"
    with checkpoint.open("xb") as stream:
        torch.save({"state_dict": model.state_dict(), "metadata": metrics}, stream)
    save_json(output / "metrics.json", {**metrics, "checkpoint_sha256": digest(checkpoint)})


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
        return hasher.hexdigest()


def load_checkpoint(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    metadata = checkpoint["metadata"]
    if (metadata["format"] != "gpt-phase1-v1" or metadata["protocol"] != data.PROTOCOL
            or metadata["corpus_sha256"] != data.SHA256):
        raise ValueError("Incompatible checkpoint or data protocol")
    config = RunConfig.parse(metadata["config"])
    setup(config)
    model = GPT(config.model)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), config, metadata
