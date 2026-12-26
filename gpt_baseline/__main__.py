"""Command line interface for Phase I."""

import argparse
import json
from pathlib import Path

import torch

from . import data
from .benchmark import benchmark
from .experiment import RunConfig, evaluate, load_checkpoint, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="task", required=True)
    commands.add_parser("prepare", help="Fetch and verify Tiny Shakespeare")
    training = commands.add_parser("train")
    training.add_argument("--config", type=Path, default=Path("configs/phase1.json"))
    training.add_argument("--output", type=Path, required=True, help="New run directory")
    for name in ("evaluate", "benchmark", "generate"):
        command = commands.add_parser(name)
        command.add_argument("checkpoint", type=Path)
        if name == "benchmark":
            command.add_argument("--output", type=Path, required=True)
        if name == "generate":
            command.add_argument("--prompt", default="ROMEO:")
            command.add_argument("--count", type=int, default=128)
            command.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()
    if args.task == "prepare":
        data.prepare()
        print(data.PATH, data.SHA256)
    elif args.task == "train":
        config = RunConfig.parse(json.loads(args.config.read_text(encoding="utf-8")))
        train(config, args.output)
    elif args.task == "benchmark":
        benchmark(args.checkpoint, args.output)
    else:
        model, config, metadata = load_checkpoint(args.checkpoint)
        if args.task == "evaluate":
            _, validation = data.load_data()
            scores = evaluate(model, validation, config.batch_size)
            print(json.dumps({"validation": scores, "recorded": metadata["validation_final"]}, indent=2))
        else:
            if not args.prompt:
                parser.error("Prompt must contain at least one byte")
            torch.manual_seed(config.seed)
            prompt = torch.tensor([list(args.prompt.encode("utf-8"))])
            ids = model.generate(prompt, args.count, args.temperature)
            print(bytes(ids[0].tolist()).decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()
