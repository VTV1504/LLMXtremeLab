"""Check the recorded Phase I benchmark, optionally against a fresh training run."""

import argparse
import json
from pathlib import Path

import torch

from gpt_baseline.experiment import digest, environment, load_checkpoint


REFERENCE = Path("runs/phase1-seed42")
CHECKPOINT_SHA256 = "13cbc572a8ae3ee39f3903a016c1f9e6de32c9a2160379f1851e89fa4019694e"
BENCHMARK_SHA256 = "043786c00b0353d94749a1f1b2f5150c5c24cc8c7bd99d507180cc66e75ee8aa"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verified_model(folder: Path):
    path = folder / "model.pt"
    metrics = read(folder / "metrics.json")
    checksum = metrics.pop("checkpoint_sha256")
    check(digest(path) == checksum, f"Digest mismatch in {folder}")
    model, _, metadata = load_checkpoint(path)
    check(metadata == metrics, f"Metrics mismatch in {folder}")
    return model.state_dict(), metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    check(digest(REFERENCE / "model.pt") == CHECKPOINT_SHA256, "Reference changed")
    state, info = verified_model(REFERENCE)
    check(digest(REFERENCE / "benchmark.json") == BENCHMARK_SHA256, "Benchmark changed")
    benchmark = read(REFERENCE / "benchmark.json")
    check(benchmark["checkpoint_sha256"] == CHECKPOINT_SHA256, "Wrong benchmark checkpoint")
    check(info["config"] == read(Path("configs/phase1.json")), "Reference config changed")
    check(info["environment"]["source_sha256"] == environment()["source_sha256"],
          "Reference source changed")
    print("Reference checkpoint, source, config and metrics match.")
    if args.replay:
        if not (args.replay / "metrics.json").is_file():
            parser.error("Replay metrics missing. Complete training before comparing runs.")
        check(not args.replay.samefile(REFERENCE), "Replay must be a separate run")
        replay, other = verified_model(args.replay)
        for key in ("config", "training_tokens", "protocol", "corpus_sha256",
                    "validation_initial", "validation_final"):
            check(info[key] == other[key], f"Replay mismatch: {key}")
        check(state.keys() == replay.keys(), "State dict keys differ")
        for name in state:
            check(torch.equal(state[name], replay[name]), f"Replay mismatch: {name}")
        print(f"Replay validation and all {len(state)} tensors match exactly.")


if __name__ == "__main__":
    main()
