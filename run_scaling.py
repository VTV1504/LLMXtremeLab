"""Train the Phase I depth sweep without changing the frozen baseline package."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch.nn import functional as F

from gpt_baseline import data
from gpt_baseline.experiment import RunConfig, digest, environment, evaluate, setup
from gpt_baseline.model import GPT
from run_phase1_study import load_plan
from verify_reference import REFERENCE, check, read, verified_model

SCALING_PLAN = Path("configs/phase1_scaling.json")
STUDY = Path("runs/phase1-study")


def write_once(path, payload):
    text = json.dumps(payload, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text + "\n")


def schedule():
    study, configs = load_plan()
    plan = read(SCALING_PLAN)
    check(plan["depths"] == [2, 4, 6, 8] and plan["seed_order"] == study["seeds"],
          "Unexpected depth or seed")
    check(plan["eval_steps"] == list(range(0, 401, 100)) and plan["train_probe_targets"] == 8192,
          "Evaluation schedule changed")
    runs = []
    for values, order in zip(configs, plan["depth_order"], strict=True):
        base = RunConfig.parse(values)
        check(sorted(order) == plan["depths"] and base.steps == plan["eval_steps"][-1],
              "Missing depth or incorrect budget")
        for depth in order:
            runs.append(replace(base, model=replace(base.model, layers=depth)))
    return {"scaling": plan, "study": study, "base": configs[0],
            "runner_sha256": digest(Path(__file__))}, runs


def folder(root, cfg):
    return root / f"depth{cfg.model.layers}-seed{cfg.seed}"


def compare_reference(model, seed, curve):
    source = REFERENCE if seed == 42 else STUDY / f"seed{seed}"
    state, metadata = verified_model(source)
    expected = next(r for r in read(STUDY / "summary.json")["runs"] if r["seed"] == seed)
    check(digest(source / "model.pt") == expected["checkpoint_sha256"], "Old checkpoint changed")
    check(curve[0]["validation"] == metadata["validation_initial"]
          and curve[-1]["validation"] == metadata["validation_final"], "Validation drift")
    current = model.state_dict()
    check(current.keys() == state.keys() and all(torch.equal(current[k], v) for k, v in state.items()),
          f"Reference weights differ for seed {seed}")
    return len(state)


def train_curve(cfg, train, val, plan):
    setup(cfg)
    model = GPT(cfg.model)
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": cfg.weight_decay},
         {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0}],
        lr=cfg.learning_rate, betas=(0.9, 0.95))
    rng = torch.Generator().manual_seed(cfg.seed)
    probe = train[:plan["train_probe_targets"] + 1]
    check(len(probe) == plan["train_probe_targets"] + 1, "Training probe too short")
    batches = hashlib.sha256()
    curve = []
    wall = cpu = 0.0
    previous = 0
    started = time.perf_counter()
    for step in plan["eval_steps"]:
        losses = []
        if step > previous:
            wall_start, cpu_start = time.perf_counter(), time.process_time()
            for _ in range(previous, step):
                x, y = data.sample_batch(train, cfg.batch_size, cfg.model.context, rng)
                batches.update(y.contiguous().numpy().tobytes())
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x).flatten(0, 1), y.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.item())
            wall += time.perf_counter() - wall_start
            cpu += time.process_time() - cpu_start
        scores = evaluate(model, val, cfg.batch_size)
        point = {"step": step, "training_tokens": step * cfg.batch_size * cfg.model.context,
                 "train_interval_loss": sum(losses) / len(losses) if losses else None,
                 "train_probe": evaluate(model, probe, cfg.batch_size), "validation": scores}
        curve.append(point)
        previous = step
        print(f"depth={cfg.model.layers} seed={cfg.seed} step={step} "
              f"bpb={scores['bits_per_byte']:.6f}", flush=True)
    tokens = cfg.steps * cfg.batch_size * cfg.model.context
    info = {
        "format": "gpt-phase1-v1", "config": asdict(cfg), "protocol": data.PROTOCOL,
        "corpus_sha256": data.SHA256, "environment": environment(),
        "train_bytes": len(train), "validation_bytes": len(val),
        "parameters": sum(p.numel() for p in model.parameters()),
        "weights_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "optimizer": "AdamW, betas=(0.9,0.95), constant LR, decay matrices only",
        "training_tokens": tokens, "target_stream_sha256": batches.hexdigest(),
        "train_wall_s": wall, "train_cpu_s": cpu, "train_tokens_s": tokens / wall,
        "train_and_validation_wall_s": time.perf_counter() - started,
        "validation_initial": curve[0]["validation"], "validation_final": curve[-1]["validation"],
        "curve": curve,
    }
    return model, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest, runs = schedule()
    setup(runs[0])
    check(environment() == read(REFERENCE / "metrics.json")["environment"], "Reference drift")
    train, val = data.load_data()
    check(len(val) - 1 == manifest["study"]["validation_targets"], "Wrong validation split")
    args.output.mkdir(parents=True, exist_ok=False)
    write_once(args.output / "plan.json", manifest)
    for cfg in runs:
        out = folder(args.output, cfg)
        out.mkdir()
        model, info = train_curve(cfg, train, val, manifest["scaling"])
        if cfg.model.layers == 6:
            info["matched_reference_tensors"] = compare_reference(model, cfg.seed, info["curve"])
        checkpoint = out / "model.pt"
        with checkpoint.open("xb") as stream:
            torch.save({"metadata": info, "state_dict": model.state_dict()}, stream)
        write_once(out / "metrics.json", {**info, "checkpoint_sha256": digest(checkpoint)})
        print(f"Saved {out} in {info['train_and_validation_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
