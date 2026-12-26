"""One approved sequential experiment, with strict gates before leaving step 400."""

import argparse
import json
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import psutil
import torch

from gpt_baseline import data
from gpt_baseline.benchmark import timings
from gpt_baseline.experiment import digest, environment, setup
from gpt_baseline.model import GPT
from .engine import Trainer, checked, reference_check
from .protocol import (FROZEN, PLAN, SNAPSHOT, load, matches, matrix, name,
                       require, signature, source_hashes, write)

BUDGET = PLAN["budget"]
GIB = 2**30


def resources(root):
    available = psutil.virtual_memory().available
    disk = shutil.disk_usage(root).free
    require(available >= BUDGET["min_ram_gib"]*GIB and disk >= BUDGET["min_disk_gib"]*GIB,
            f"Reserve breached: RAM={available/GIB:.2f} disk={disk/GIB:.2f} GiB")
    return available/GIB, disk/GIB


def schedule(cfg, group):
    main = PLAN[group]["steps"]
    extra = matches(cfg.model.layers) if group == "B" else {}
    return [(k, k in main, extra.get(k)) for k in sorted(set(main).union(extra))]


def estimated_train(cfg):
    depths = load("runs/phase1-scaling/summary.json")["depths"]
    return depths[str(cfg.model.layers)]["train_wall_s"]["mean"]*cfg.steps/400


def forecast(root, job, step, train_wall, started):
    jobs = matrix()
    old, pending = 0., 0.
    spent = train_wall
    for key, cfg in jobs.items():
        est = estimated_train(cfg)
        result = root/key/"result.json"
        if result.exists():
            old += est
            spent += load(result)["train_wall_s"]
        elif key == job:
            old += est*step/cfg.steps
            pending += est*(1-step/cfg.steps)
        else:
            pending += est
    ratio = max(1., spent/old) if old >= 40 else 1.
    # Include time for evaluation, startup, inference and independent analysis.
    count = sum(not (root/k/"result.json").exists() for k in jobs)
    total = time.time()-started + pending*ratio*1.08 + count*22 + 900
    return total


def train_job(root, key, cfg, started):
    group = key[0]
    out = root/key
    out.mkdir()
    train, val = data.load_data()
    runner = Trainer(cfg, train, val)
    require(environment() == FROZEN["environment"], "Phase I environment changed")
    require(len(val)-1 == PLAN["validation_targets"], "Validation length changed")
    write(out/"config.json", {**signature(cfg), "environment": environment()})
    previous = 0
    saved = 0.
    tick = time.perf_counter()
    for step, main, target in schedule(cfg, group):
        while runner.step < step:
            runner.advance(min(runner.step+100, step))
            remaining = forecast(root, key, runner.step, runner.wall, started)
            try:
                resources(root)
                require(remaining <= BUDGET["max_seconds"], f"Forecast {remaining:.1f}s exceeds cap")
            except ValueError:
                runner.save(out/f"halted-{runner.step}.pt")
                raise
        point = runner.measure(main, previous, target)
        if main:
            receipt = runner.save(out/f"step-{step}.pt")
            saved += receipt["save_wall_s"]
            point["checkpoint_sha256"] = receipt["sha256"]
            point["checkpoint_io_s"] = saved
            previous = step
        point["elapsed_s"] = time.perf_counter()-tick
        write(out/f"point-{step}.json", point)
        if group == "B" and main and step <= 400:
            matched = reference_check(runner, point)
            if step == 400:
                restored = checked(out/"step-400.pt", cfg, 400)
                torch.testing.assert_close(restored["model"], runner.model.state_dict(), atol=0, rtol=0)
                torch.testing.assert_close(restored["optimizer"], runner.opt.state_dict(), atol=0, rtol=0)
                del restored
                write(out/"gate.json", {"step": step, "identical_tensors": matched,
                                         "targets": point["data_sha256"]["targets"]})
        print(key, step, round(point["validation"]["bits_per_byte"], 6),
              f"train={runner.wall:.1f}s elapsed={point['elapsed_s']:.1f}s", flush=True)
    write(out/"result.json", {"job": key, "config": asdict(cfg), "tokens": point["tokens"],
                              "train_wall_s": runner.wall, "train_cpu_s": runner.cpu,
                              "elapsed_s": time.perf_counter()-tick, "eval_wall_s": runner.eval_wall,
                              "save_wall_s": saved, "final_hash": receipt["sha256"],
                              "peak_bytes": psutil.Process().memory_info().peak_wset})


@torch.inference_mode()
def benchmark(out, cfg):
    setup(cfg)
    path = out/f"step-{cfg.steps}.pt"
    state = checked(path, cfg, cfg.steps)
    model = GPT(cfg.model)
    model.load_state_dict(state["model"], strict=True)
    del state
    model.eval()
    ids = torch.arange(128).unsqueeze(0)
    forward = timings(lambda: model(ids), 10, 100, 128)
    decode = timings(lambda: model.generate(ids, 32, 0), 2, 20, 32)
    write(out/"inference.json", {"checkpoint_sha256": digest(path), "environment": environment(),
          "forward": forward, "greedy_32": decode, "process_peak_bytes": psutil.Process().memory_info().peak_wset,
          "batch": 1, "cache": False, "prompt": "0..127", "includes_full_checkpoint_load": True})


def reuse(root):
    sources = []
    for depth in PLAN["C"]["depths"]:
        key = name("B", depth, 42, .001)
        cfg = matrix()[key]
        folder = root/key
        path = folder/"step-1000.pt"
        state = checked(path, cfg, 1000)
        point = load(folder/"point-1000.json")
        require(point["checkpoint_sha256"] == digest(path) and
                state["metadata"]["sampler_hashes"] == point["data_sha256"], "Invalid reuse point")
        require([s for s, _, _ in schedule(cfg, "B") if s <= 1000] == PLAN["C"]["steps"]
                and PLAN["schedule"] == "constant"
                and all(r[2] == .001 for r in state["history"]), "Pilot protocol differs")
        sources.append({"source": key, "step": 1000, "sha256": digest(path),
                        "data_sha256": point["data_sha256"], "validation": point["validation"]})
    require(sources[0]["data_sha256"] == sources[1]["data_sha256"], "Unpaired pilot data")
    write(root/"reuse.json", sources)


def run(root):
    require(not root.exists(), "Choose a new output directory")
    resources(root.parent)
    jobs = matrix()
    require(len(jobs) <= BUDGET["max_runs"] and
            sum(c.steps*c.batch_size*c.model.context for c in jobs.values()) <= BUDGET["max_tokens"],
            "Exceeded study budget")
    require(digest(SNAPSHOT/"snapshot.zip") == load(SNAPSHOT/"checksums.json")["archive_sha256"],
            "Frozen snapshot mismatch")
    root.mkdir()
    started = time.time()
    write(root/"study.json", {"plan": PLAN, "started": started, "code": source_hashes(),
                              "jobs": {k: asdict(c) for k,c in jobs.items()}})
    try:
        for i, (key, cfg) in enumerate(jobs.items()):
            free = resources(root)
            projection = forecast(root, key, 0, 0., started)
            require(projection <= BUDGET["max_seconds"], f"Projected {projection:.1f}s exceeds cap")
            print("START", i+1, key, "RAM/disk", free, "forecast total min", round(projection/60,1),
                  flush=True)
            for role in ("train", "benchmark"):
                subprocess.run([sys.executable, "-u", "-m", "phase1_5.execute", str(root),
                                "--worker", role, "--job", key], check=True)
            if i == 1:
                reuse(root)
            elapsed = time.time()-started
            with (root/"completed.jsonl").open("a", encoding="utf-8") as out:
                out.write(json.dumps({"job": key, "elapsed_s": elapsed})+"\n")
            print("DONE", key, f"{elapsed/60:.2f} min", flush=True)
        write(root/"complete.json", {"elapsed_s": time.time()-started, "jobs": list(jobs)})
    except BaseException:
        write(root/"failure.json", {"elapsed_s": time.time()-started, "trace": traceback.format_exc()})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--worker", choices=["train","benchmark"])
    parser.add_argument("--job")
    args = parser.parse_args()
    if args.worker:
        study = load(args.root/"study.json")
        require(study["code"] == source_hashes() and study["plan"] == PLAN, "Plan or code changed")
        cfg = matrix()[args.job]
        if args.worker == "train":
            train_job(args.root, args.job, cfg, study["started"])
        else:
            benchmark(args.root/args.job, cfg)
    else:
        run(args.root)
