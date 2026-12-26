"""Measure inference, verify each training run and compare depths by matched seed."""

import argparse
import csv
import io
import math
import statistics
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from gpt_baseline import data
from gpt_baseline.experiment import digest, evaluate, load_checkpoint
from run_scaling import compare_reference, folder, schedule, write_once
from summarize_phase1 import verify_timings
from verify_reference import REFERENCE, check, read


def benchmark_all(root, configs):
    """Use one fresh process per model so memory peaks are independent."""
    for cfg in configs:
        run = folder(root, cfg)
        output = run / "benchmark.json"
        if output.exists():
            continue
        print(f"Measuring {run.name}", flush=True)
        subprocess.run([sys.executable, "-m", "gpt_baseline", "benchmark", run / "model.pt",
                        "--output", output], stdout=subprocess.DEVNULL, check=True)


def check_curve(curve, cfg, plan):
    check([p["step"] for p in curve] == plan["scaling"]["eval_steps"], "Wrong milestones")
    for point in curve:
        check(point["training_tokens"] == point["step"] * cfg.batch_size * cfg.model.context,
              "Incorrect token count")
        loss = point["train_interval_loss"]
        check(loss is None if not point["step"] else math.isfinite(loss) and loss > 0,
              "Invalid training loss")
        for key, targets in (("validation", plan["study"]["validation_targets"]),
                             ("train_probe", plan["scaling"]["train_probe_targets"])):
            scores = point[key]
            nats = scores["nats_per_byte"]
            check(scores["targets"] == targets and math.isfinite(nats) and nats >= 0
                  and math.isclose(math.exp(nats), scores["perplexity"])
                  and math.isclose(nats / math.log(2), scores["bits_per_byte"]),
                  f"Inconsistent {key} scores")


def verify_run(run, cfg, plan, train, val):
    checkpoint = run / "model.pt"
    metrics = read(run / "metrics.json")
    bench = read(run / "benchmark.json")
    sha = metrics.pop("checkpoint_sha256")
    check(sha == digest(checkpoint) == bench["checkpoint_sha256"], f"Hash mismatch in {run}")
    model, actual, info = load_checkpoint(checkpoint)
    check(actual == cfg and metrics == info and bench["config"] == asdict(cfg), "Run mismatch")
    ref = read(REFERENCE / "metrics.json")
    check(info["environment"] == bench["environment"] == ref["environment"]
          and info["optimizer"] == ref["optimizer"], "Environment or optimizer changed")
    check(info["training_tokens"] == bench["training_tokens"] == plan["study"]["training_tokens_per_seed"]
          and info["parameters"] == bench["parameters"] == sum(p.numel() for p in model.parameters())
          and info["weights_bytes"] == bench["weights_bytes"] == 4 * info["parameters"],
          "Model size or training budget changed")
    check(info["train_bytes"] == len(train) and info["validation_bytes"] == len(val)
          and info["train_cpu_s"] > 0 and info["train_wall_s"] > 0
          and math.isclose(info["train_tokens_s"], info["training_tokens"] / info["train_wall_s"]),
          "Split or timing mismatch")
    curve = info["curve"]
    check_curve(curve, cfg, plan)
    probe = train[:plan["scaling"]["train_probe_targets"] + 1]
    check(curve[0]["validation"] == info["validation_initial"]
          and evaluate(model, val, cfg.batch_size) == curve[-1]["validation"] == info["validation_final"]
          and evaluate(model, probe, cfg.batch_size) == curve[-1]["train_probe"],
          f"Final scores changed in {run}")
    if cfg.model.layers == 6:
        check(compare_reference(model, cfg.seed, curve) == info["matched_reference_tensors"],
              "Reference mismatch")
    check(bench["batch_size"] == 1 and not bench["kv_cache"]
          and bench["prompt"] == "arange(context) % 256", "Unexpected benchmark input")
    verify_timings(bench["forward"], 10, 100, cfg.model.context)
    verify_timings(bench["greedy_32"], 2, 20, 32)
    row = {
        "depth": cfg.model.layers, "seed": cfg.seed, "parameters": info["parameters"],
        "target_stream_sha256": info["target_stream_sha256"],
        "checkpoint_sha256": sha, "benchmark_sha256": digest(run / "benchmark.json"),
        "train_wall_s": info["train_wall_s"], "train_cpu_s": info["train_cpu_s"],
        "train_tokens_s": info["train_tokens_s"],
        "train_and_validation_wall_s": info["train_and_validation_wall_s"],
        "forward_median_ms": bench["forward"]["median_ms"],
        "greedy_tokens_s": bench["greedy_32"]["tokens_s"],
        "peak_working_set_mib": bench["process_peak_working_set_bytes"] / 2**20,
    }
    points = [{
        "depth": cfg.model.layers, "seed": cfg.seed, "step": p["step"],
        "training_tokens": p["training_tokens"], "train_interval_loss": p["train_interval_loss"],
        "train_probe_loss": p["train_probe"]["nats_per_byte"],
        "validation_loss": p["validation"]["nats_per_byte"],
        "bits_per_byte": p["validation"]["bits_per_byte"],
        "perplexity": p["validation"]["perplexity"],
    } for p in curve]
    return {**row, **points[-1]}, points


def stats(values):
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def reduce_runs(rows, depths, seeds):
    indexed = {(r["depth"], r["seed"]): r for r in rows}
    expected = {(d, s) for d in depths for s in seeds}
    check(len(rows) == len(expected) and set(indexed) == expected, "Incomplete or duplicated runs")
    for s in seeds:
        check(len({indexed[d, s]["target_stream_sha256"] for d in depths}) == 1,
              f"Different training targets for seed {s}")
    check(len({indexed[6, s]["target_stream_sha256"] for s in seeds}) == len(seeds),
          "Identical training targets for different seeds")
    summary = {}
    for d in depths:
        group = [indexed[d, s] for s in seeds]
        check(len({r["parameters"] for r in group}) == 1, "Model size changed across seeds")
        fields = ("train_probe_loss", "validation_loss", "bits_per_byte", "perplexity",
                  "train_wall_s", "train_cpu_s", "train_tokens_s", "forward_median_ms",
                  "greedy_tokens_s", "peak_working_set_mib")
        delta = [indexed[d, s]["bits_per_byte"] - indexed[6, s]["bits_per_byte"] for s in seeds]
        summary[str(d)] = {
            "parameters": group[0]["parameters"],
            **{k: stats([r[k] for r in group]) for k in fields},
            "delta_bpb_vs_6": {**stats(delta), "paired": delta},
        }
    return summary


def export_csv(path, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if path.exists():
        check(path.read_text(encoding="utf-8") == buffer.getvalue(), f"Changed {path}")
    else:
        with path.open("x", encoding="utf-8", newline="") as stream:
            stream.write(buffer.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--benchmark", action="store_true", help="Measure missing benchmarks")
    args = parser.parse_args()
    plan, configs = schedule()
    check(read(args.root / "plan.json") == plan, "Plan or training source changed")
    if args.benchmark:
        benchmark_all(args.root, configs)
    train, val = data.load_data()
    rows, points = [], []
    for cfg in sorted(configs, key=lambda c: (c.model.layers, c.seed)):
        row, curve = verify_run(folder(args.root, cfg), cfg, plan, train, val)
        rows.append(row)
        points.extend(curve)
    scaling = plan["scaling"]
    summary = {
        "depths": reduce_runs(rows, scaling["depths"], scaling["seed_order"]),
        "total_training_tokens": sum(r["training_tokens"] for r in rows),
        "total_train_wall_s": sum(r["train_wall_s"] for r in rows),
        "total_train_cpu_s": sum(r["train_cpu_s"] for r in rows),
        "total_train_and_validation_s": sum(r["train_and_validation_wall_s"] for r in rows),
        "runs": rows,
    }
    path = args.root / "summary.json"
    if path.exists():
        check(read(path) == summary, "Summary changed")
    else:
        write_once(path, summary)
    export_csv(args.root / "curves.csv", points)
    export_csv(args.root / "runs.csv", rows)
    print(f"Verified {len(rows)} runs and {len(points)} measurements.")


if __name__ == "__main__":
    main()
