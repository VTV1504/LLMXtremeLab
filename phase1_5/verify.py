"""Verify frozen inputs, full checkpoints, reuse provenance and all direct observations."""

import math
import time
from pathlib import Path

import torch

from gpt_baseline import data
from gpt_baseline.experiment import digest, evaluate, setup
from gpt_baseline.model import GPT
from summarize_phase1 import verify_timings
from .diagnostics import activations
from .engine import checked
from .execute import schedule, resources
from .protocol import (FROZEN, PLAN, SNAPSHOT, flops, load, matrix, name, require,
                       source_hashes, signature)


def frozen_check():
    saved = load(SNAPSHOT / "checksums.json")
    require(digest(SNAPSHOT / "snapshot.zip") == saved["archive_sha256"], "Snapshot changed")
    for file, checksum in saved["files"].items():
        if file != "docs/phase1_5/experiment_manifest.json":
            require(digest(Path(file)) == checksum, f"Frozen file changed: {file}")
    return len(saved["files"])-1


def verify_point(point, cfg, step, main, ref):
    require((step, main, ref) == (point["step"], point["main"], point["target_gpt6_step"]),
            "Wrong schedule")
    n = cfg.model.layers
    require(point["parameters"] == 49408 + n*197120 and point["tokens"] == 512*step
            and point["lr"] == cfg.learning_rate and point["flops"] == flops(n)*512*step,
            "Budget mismatch")
    if ref:
        target = 512*ref*flops(6)
        require(point["target_flops"] == target and
                abs(point["flops"] - target) <= 256*flops(n)
                and math.isclose(point["flops_error_pct"], 100*(point["flops"]-target)/target),
                "Mismatch in compute comparison")
    v = point["validation"]
    require(v["targets"] == 55769 and math.isfinite(v["perplexity"])
            and math.isclose(math.exp(v["nats_per_byte"]), v["perplexity"])
            and math.isclose(math.log2(v["perplexity"]), v["bits_per_byte"]),
            "Invalid scores")


def validate_model(state, cfg, train, val, point):
    model = GPT(cfg.model)
    model.load_state_dict(state["model"], strict=True)
    require(evaluate(model, val, cfg.batch_size) == point["validation"]
            and evaluate(model, train[:8193], cfg.batch_size) == point["train_probe"],
            "Checkpoint validation drift")
    require(activations(model, train[:512].view(4, 128)) == point["activations"],
            "Activation probe drift")


def verify_all(root):
    import hashlib

    tick = time.perf_counter()
    frozen_count = frozen_check()
    study, done = load(root/"study.json"), load(root/"complete.json")
    jobs = matrix()
    require(study["code"] == source_hashes() and study["plan"] == PLAN
            and done["jobs"] == list(jobs), "Plan drift or missing job")
    require(done["elapsed_s"] < PLAN["budget"]["max_seconds"], "Elapsed cap")
    train, val = data.load_data()
    initial, streams, rngs = {}, {}, {}
    verified, measured, total = 0, 0, 0
    for key, cfg in jobs.items():
        resources(root)
        require(done["elapsed_s"] + time.perf_counter() - tick < 10800, "Analysis deadline")
        setup(cfg)
        folder = root/key
        info, bench = load(folder/"result.json"), load(folder/"inference.json")
        meta = load(folder/"config.json")
        require(meta == {**signature(cfg), "environment": FROZEN["environment"]}
                and bench["environment"] == meta["environment"], "Different environments")
        require(info["final_hash"] == bench["checkpoint_sha256"] == digest(folder/f"step-{cfg.steps}.pt"),
                "Inference source mismatch")
        verify_timings(bench["forward"], 10, 100, 128)
        verify_timings(bench["greedy_32"], 2, 20, 32)
        if key.startswith("B"):
            require(load(folder/"gate.json")["identical_tensors"] == 4+8*cfg.model.layers,
                    "Missing gate")
        sampler = torch.Generator().manual_seed(cfg.seed)
        hs = [hashlib.sha256() for _ in range(3)]
        order = []
        previous, prior_wall, prior_history = 0, -1, []
        for step, main, target in schedule(cfg, key[0]):
            p = load(folder/f"point-{step}.json")
            verify_point(p, cfg, step, main, target)
            require(p["train_wall_s"] > prior_wall, "Nonmonotonic clock")
            prior_wall = p["train_wall_s"]
            while len(order) < step:
                starts = torch.randint(len(train)-128, (4,), generator=sampler)
                order.append(starts.tolist())
                block = train.unfold(0, 129, 1)[starts]
                for h, item in zip(hs, [starts, block[:, :-1], block[:, 1:]], strict=True):
                    h.update(item.numpy().astype("<i8", copy=False).tobytes())
            expected = dict(zip(("starts", "inputs", "targets"), (h.hexdigest() for h in hs)))
            require(p["data_sha256"] == expected == streams.setdefault((cfg.seed, step), expected),
                    "Data pairing mismatch")
            measured += 1
            if not main:
                continue
            path = folder/f"step-{step}.pt"
            state = checked(path, cfg, step)
            require(digest(path) == p["checkpoint_sha256"] and state["offsets"] == order
                    and state["metadata"]["sampler_hashes"] == expected
                    and torch.equal(sampler.get_state(), state["sampler"]), "Sampler mismatch")
            history = state["history"]
            require(history[:previous] == prior_history and all(
                len(r) == 3+cfg.model.layers and r[2] == cfg.learning_rate
                and all(math.isfinite(x) for x in r) for r in history[previous:]), "History drift")
            if step:
                require(p["train_loss_interval"] == sum(r[0] for r in history[previous:])/(step-previous)
                        and p["train_loss_last100"] == sum(r[0] for r in history[-100:])/100,
                        "Loss interval mismatch")
            else:
                init = hashlib.sha256(b"".join(t.numpy().tobytes() for t in state["model"].values())).hexdigest()
                require(init == initial.setdefault((cfg.model.layers, cfg.seed), init), "LR initialization drift")
            rng = state["torch_rng"]
            require(torch.equal(rng, rngs.setdefault((cfg.model.layers, cfg.seed, step), rng)),
                    "Dropout RNG mismatch across LR")
            validate_model(state, cfg, train, val, p)
            if step == 400 and key[0] == "B":
                source = Path(f"runs/phase1-scaling/depth{cfg.model.layers}-seed{cfg.seed}/model.pt")
                old = torch.load(source, weights_only=True, map_location="cpu")["state_dict"]
                torch.testing.assert_close(old, state["model"], atol=0, rtol=0)
            previous, prior_history = step, history
            verified += 1
        total += info["tokens"]
        print("Verified", key, verified, "checkpoints", flush=True)
    for item, depth in zip(load(root/"reuse.json"), (2, 6), strict=True):
        key = name("B", depth, 42, .001)
        require(item["source"] == key and item["sha256"] == digest(root/key/"step-1000.pt")
                and item["validation"] == load(root/key/"point-1000.json")["validation"],
                "Reuse source mismatch")
    require((total, verified, measured) == (26624000, 120, 150), "Count mismatch")
    return {"checkpoints_rescored": verified, "observations_verified": measured,
            "tokens": total, "jobs": len(jobs), "frozen_files_verified": frozen_count,
            "elapsed_s": time.perf_counter()-tick}
