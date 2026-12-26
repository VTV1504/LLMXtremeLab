"""Pinned small corpus, identity byte encoding, and isolated data partitions."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import torch
from torch import Tensor


URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
PATH = Path("data/tinyshakespeare.txt")
PROTOCOL = "tinyshakespeare-raw-bytes-90-5-5-contiguous-v1"


def verify(raw: bytes):
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Corpus checksum mismatch. Check the source and line endings.")


def prepare():
    if PATH.exists():
        verify(PATH.read_bytes())
        return
    with urlopen(URL, timeout=30) as response:
        raw = response.read(1_200_000)
    verify(raw)
    PATH.parent.mkdir(exist_ok=True)
    with PATH.open("xb") as stream:
        stream.write(raw)


def partitions(raw: bytes) -> tuple[Tensor, Tensor]:
    train_end = len(raw) * 90 // 100
    val_end = len(raw) * 95 // 100
    # Never expose the reserved tail to training or validation.
    train = torch.frombuffer(bytearray(raw[:train_end]), dtype=torch.uint8).long()
    val = torch.frombuffer(bytearray(raw[train_end:val_end]), dtype=torch.uint8).long()
    return train, val


def load_data() -> tuple[Tensor, Tensor]:
    raw = PATH.read_bytes()
    verify(raw)
    return partitions(raw)


def sample_batch(data: Tensor, batch_size: int, context: int, rng: torch.Generator):
    if len(data) <= context:
        raise ValueError("Training partition is too short")
    windows = data.unfold(0, context + 1, 1)
    starts = torch.randint(len(windows), (batch_size,), generator=rng)
    batch = windows[starts]
    return batch[:, :-1], batch[:, 1:]


def validation_batches(data: Tensor, batch_size: int, context: int):
    """Score every target exactly once, including the last partial window."""
    full = (len(data) - 1) // context
    if full:
        windows = data.unfold(0, context + 1, context)
        for batch in windows.split(batch_size):
            yield batch[:, :-1], batch[:, 1:]
    tail = data[full * context:].unsqueeze(0)
    if tail.size(1) > 1:
        yield tail[:, :-1], tail[:, 1:]
