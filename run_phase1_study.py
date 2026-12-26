"""Extend the frozen Phase I reference with two independent CPU runs."""

import argparse
import subprocess
import sys
from pathlib import Path

from gpt_baseline import data
from gpt_baseline.experiment import RunConfig, digest, environment, save_json, setup
from verify_reference import REFERENCE, CHECKPOINT_SHA256, check, read

PLAN = Path("configs/phase1_study.json")


def study_configs(plan, reference):
    seeds = plan["seeds"]
    check(len(seeds) == 3 and seeds[0] == reference["seed"]
          and all(type(s) is int and 0 <= s < 2**32 for s in seeds)
          and len(set(seeds)) == len(seeds), "Expected reference and two distinct seeds")
    check(plan["protocol"] == data.PROTOCOL and plan["corpus_sha256"] == data.SHA256,
          "Unexpected corpus or protocol")
    tokens = reference["steps"] * reference["batch_size"] * reference["model"]["context"]
    check(plan["training_tokens_per_seed"] == tokens, "Token budget mismatch")
    check(plan["primary_metric"] == "bits_per_byte", "Unexpected primary metric")
    return [{**reference, "seed": seed} for seed in seeds]


def load_plan():
    plan = read(PLAN)
    reference = read(Path(plan["reference_config"]))
    check(digest(REFERENCE / "model.pt") == CHECKPOINT_SHA256, "Reference changed")
    check(reference == read(REFERENCE / "metrics.json")["config"], "Config changed")
    return plan, study_configs(plan, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New study directory")
    args = parser.parse_args()
    subprocess.run([sys.executable, "verify_reference.py"], check=True)
    plan, configs = load_plan()
    setup(RunConfig.parse(configs[0]))
    check(environment() == read(REFERENCE / "metrics.json")["environment"],
          "This study combines runs on the original CPU and software environment only.")
    train, validation = data.load_data()
    check(len(validation) - 1 == plan["validation_targets"], "Validation size changed")
    del train, validation
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "plan.json", plan)
    for config in configs[1:]:
        name = f"seed{config['seed']}"
        config_path = args.output / f"{name}.json"
        folder = args.output / name
        save_json(config_path, config)
        cli = [sys.executable, "-m", "gpt_baseline"]
        subprocess.run([*cli, "train", "--config", config_path, "--output", folder], check=True)
        subprocess.run([*cli, "benchmark", folder / "model.pt",
                        "--output", folder / "benchmark.json"], check=True)


if __name__ == "__main__":
    main()
