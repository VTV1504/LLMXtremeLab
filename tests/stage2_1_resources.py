"""Measure a CPU-only synthetic fixture in a fresh process, without updates."""

import hashlib
import json
import os
import shutil
import statistics
import tempfile
import time
from pathlib import Path

import psutil
import torch

from gpt_baseline.experiment import evaluate
from recursive_gpt import RecursiveGPT
from tests.test_recursive_gpt import CONFIG, ce, inputs


def measure():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    model = RecursiveGPT(CONFIG)
    x, y = inputs(4, 128)
    stream = torch.arange(513) % 251
    elapsed = {k: [] for k in ("forward_ce", "backward", "forward_backward", "eval")}
    proc = psutil.Process()
    initial = proc.memory_info().rss
    initial_versions = [p._version for p in model.parameters()]
    for i in range(23):
        model.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        loss = ce(model(x), y)
        t1 = time.perf_counter()
        loss.backward()
        t2 = time.perf_counter()
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError("Nonfinite fixture")
        if i >= 3:
            elapsed["forward_ce"].append(t1 - t0)
            elapsed["backward"].append(t2 - t1)
            elapsed["forward_backward"].append(t2 - t0)
    for i in range(23):
        t0 = time.perf_counter()
        result = evaluate(model, stream, 4)
        duration = time.perf_counter() - t0
        if result["targets"] != 512 or not model.training:
            raise RuntimeError("Evaluation contract changed")
        if i >= 3:
            elapsed["eval"].append(duration)
    if initial_versions != [p._version for p in model.parameters()]:
        raise RuntimeError("Unexpected parameter mutation")
    memory = proc.memory_info()
    # Raw buffer only. No state dict or checkpoint is written.
    elapsed["write_sync_hash"] = []
    payload = bytes(6 * 2**20)
    expected = hashlib.sha256(payload).digest()
    with tempfile.TemporaryDirectory(dir=".") as root:
        for i in range(5):
            path = Path(root) / f"probe-{i}.bin"
            t0 = time.perf_counter()
            with path.open("xb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").digest() != expected:
                    raise RuntimeError("I/O mismatch")
            elapsed["write_sync_hash"].append(time.perf_counter() - t0)
    return dict(seed=42, batch=4, context=128, updates=0, warmups=3,
                rss_before=initial, rss_after=memory.rss, peak_bytes=getattr(memory, "peak_wset", None),
                disk_free_bytes=shutil.disk_usage(".").free, ram_available=psutil.virtual_memory().available,
                seconds={k: dict(median=statistics.median(v), mean=statistics.mean(v),
                                 p95=sorted(v)[int(0.95 * len(v) - 1e-9)], raw=v)
                         for k, v in elapsed.items()})


if __name__ == "__main__":
    print(json.dumps(measure(), allow_nan=False))
