"""Single-request CPU benchmark with an already loaded checkpoint."""

import math
import statistics
import time

import psutil
import torch

from .experiment import digest, environment, load_checkpoint, save_json


def timings(operation, warmup: int, repeats: int, tokens: int):
    for _ in range(warmup):
        operation()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        operation()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "warmup": warmup,
        "repeats": repeats,
        "tokens_per_call": tokens,
        "median_ms": statistics.median(samples),
        "p95_ms": sorted(samples)[math.ceil(0.95 * repeats) - 1],
        "tokens_s": tokens * 1000 / statistics.mean(samples),
        "samples_ms": samples,
    }


@torch.inference_mode()
def benchmark(checkpoint, output):
    model, config, metadata = load_checkpoint(checkpoint)
    context = config.model.context
    ids = torch.arange(context).remainder(256).unsqueeze(0)
    forward = timings(lambda: model(ids), 10, 100, context)
    decode = timings(lambda: model.generate(ids, 32, temperature=0), 2, 20, 32)
    memory = psutil.Process().memory_info()
    save_json(output, {
        "environment": environment(), "checkpoint_sha256": digest(checkpoint),
        "config": metadata["config"], "parameters": metadata["parameters"],
        "weights_bytes": metadata["weights_bytes"], "training_tokens": metadata["training_tokens"],
        "batch_size": 1, "prompt": "arange(context) % 256", "kv_cache": False,
        "forward": forward, "greedy_32": decode,
        "process_rss_bytes_after": memory.rss,
        "process_peak_working_set_bytes": getattr(memory, "peak_wset", None),
    })
