"""Verify and summarize the frozen three-seed Phase I study."""

import argparse
import math
import statistics
from pathlib import Path

from gpt_baseline import data
from gpt_baseline.experiment import digest, environment, evaluate, load_checkpoint, save_json
from run_phase1_study import load_plan
from verify_reference import BENCHMARK_SHA256, REFERENCE, check, read


def audit_windows(train_bytes, validation_bytes, context):
    """Search the training partition for each validation input plus its last target."""
    windows = [validation_bytes[i:i + context + 1]
               for i in range(0, len(validation_bytes) - 1, context)]
    return {"validation_windows": len(windows),
            "exact_matches_in_train": sum(window in train_bytes for window in windows)}


def verify_timings(result, warmup, repeats, tokens):
    samples = result["samples_ms"]
    check((result["warmup"], result["repeats"], result["tokens_per_call"])
          == (warmup, repeats, tokens), "Benchmark protocol mismatch")
    check(len(samples) == repeats and all(math.isfinite(s) and s > 0 for s in samples),
          "Invalid timing samples")
    check(result["median_ms"] == statistics.median(samples)
          and result["p95_ms"] == sorted(samples)[math.ceil(0.95 * repeats) - 1]
          and math.isclose(result["tokens_s"], 1000 * tokens / statistics.mean(samples)),
          "Inconsistent timing results")


def measure_run(folder, config, plan, validation, reference):
    checkpoint = folder / "model.pt"
    metrics = read(folder / "metrics.json")
    benchmark = read(folder / "benchmark.json")
    checksum = digest(checkpoint)
    check(checksum == metrics.pop("checkpoint_sha256") == benchmark["checkpoint_sha256"],
          f"Checkpoint mismatch in {folder}")
    model, _, metadata = load_checkpoint(checkpoint)
    check(metadata == metrics, f"Checkpoint metadata mismatch in {folder}")
    check(metrics["config"] == config == benchmark["config"], f"Config mismatch in {folder}")
    for key in ("environment", "parameters", "weights_bytes", "training_tokens"):
        check(metrics[key] == reference[key] == benchmark[key], f"Mismatch in {folder}: {key}")
    for key in ("optimizer", "train_bytes", "validation_bytes", "protocol", "corpus_sha256"):
        check(metrics[key] == reference[key], f"Mismatch in {folder}: {key}")
    check(metrics["training_tokens"] == plan["training_tokens_per_seed"], "Wrong budget")
    scores = evaluate(model, validation, config["batch_size"])
    check(scores == metrics["validation_final"] and scores["targets"] == plan["validation_targets"],
          f"Validation mismatch in {folder}")
    check(benchmark["batch_size"] == 1 and benchmark["kv_cache"] is False
          and benchmark["prompt"] == "arange(context) % 256", "Benchmark input changed")
    verify_timings(benchmark["forward"], 10, 100, config["model"]["context"])
    verify_timings(benchmark["greedy_32"], 2, 20, 32)
    return {
        "seed": config["seed"], "checkpoint_sha256": checksum,
        "benchmark_sha256": digest(folder / "benchmark.json"),
        "initial_bits_per_byte": metrics["validation_initial"]["bits_per_byte"],
        "bits_per_byte": scores["bits_per_byte"], "nats_per_byte": scores["nats_per_byte"],
        "perplexity": scores["perplexity"], "train_wall_s": metrics["train_wall_s"],
        "train_cpu_s": metrics["train_cpu_s"], "train_tokens_s": metrics["train_tokens_s"],
        "forward_median_ms": benchmark["forward"]["median_ms"],
        "greedy_32_median_ms": benchmark["greedy_32"]["median_ms"],
        "greedy_tokens_s": benchmark["greedy_32"]["tokens_s"],
        "peak_working_set_mib": benchmark["process_peak_working_set_bytes"] / 2**20,
    }


def aggregate(rows, plan):
    check([r["seed"] for r in rows] == plan["seeds"], "Missing, duplicate or unexpected seed")
    stats = {}
    for key in rows[0]:
        if key == "seed" or key.endswith("_sha256"):
            continue
        values = [r[key] for r in rows]
        check(all(math.isfinite(v) for v in values), f"Non-finite {key}")
        stats[key] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values),
                      "min": min(values), "max": max(values)}
    return {"plan": plan, "runs": rows, "statistics": stats,
            "total_training_tokens": len(rows) * plan["training_tokens_per_seed"],
            "total_train_wall_s": sum(r["train_wall_s"] for r in rows),
            "total_train_cpu_s": sum(r["train_cpu_s"] for r in rows)}


def summarize(root):
    plan, configs = load_plan()
    check(read(root / "plan.json") == plan, "Study plan changed")
    check(digest(REFERENCE / "benchmark.json") == BENCHMARK_SHA256, "Reference timing changed")
    reference = read(REFERENCE / "metrics.json")
    check(environment()["source_sha256"] == reference["environment"]["source_sha256"],
          "Reference source changed")
    training, validation = data.load_data()
    rows = []
    for config in configs:
        folder = REFERENCE
        if config["seed"] != configs[0]["seed"]:
            folder = root / f"seed{config['seed']}"
            check(read(folder.with_suffix(".json")) == config, "Seed config changed")
        rows.append(measure_run(folder, config, plan, validation, reference))
    summary = aggregate(rows, plan)
    summary["audit"] = audit_windows(bytes(training.tolist()), bytes(validation.tolist()),
                                     configs[0]["model"]["context"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    summary = summarize(args.root)
    path = args.root / "summary.json"
    if path.exists():
        check(summary == read(path), "Stored summary differs from recomputed results")
        print("All checkpoints, validation scores, timing statistics and summary match.")
    else:
        save_json(path, summary)
