"""Training and exact restoration for constant-LR CPU studies."""

import hashlib
import math
import time
from dataclasses import asdict
from pathlib import Path

import psutil
import torch
from torch.nn import functional as F

from gpt_baseline.experiment import digest, evaluate, setup
from gpt_baseline.model import GPT
from .diagnostics import activations, block_gradients
from .protocol import PLAN, FROZEN, flops, load, require, signature, write


class Trainer:
    def __init__(self, cfg, train, val, diagnostics=True):
        setup(cfg)
        self.cfg, self.train, self.val = cfg, train, val
        self.model = GPT(cfg.model)
        self.opt = torch.optim.AdamW([
            {"params": [p for p in self.model.parameters() if p.ndim >= 2],
             "weight_decay": cfg.weight_decay},
            {"params": [p for p in self.model.parameters() if p.ndim < 2], "weight_decay": 0.0}],
            lr=cfg.learning_rate, betas=(0.9, 0.95))
        self.sampler = torch.Generator().manual_seed(cfg.seed)
        self.windows = train.unfold(0, cfg.model.context + 1, 1)
        self.diagnostics = diagnostics
        self.history, self.offsets = [], []
        self.hashers = [hashlib.sha256() for _ in range(3)]
        self.wall, self.cpu, self.eval_wall = 0., 0., 0.

    @property
    def step(self):
        return len(self.history)

    def batch(self, starts):
        batch = self.windows[starts]
        x, y = batch[:, :-1], batch[:, 1:]
        for h, values in zip(self.hashers, (starts, x, y), strict=True):
            h.update(values.numpy().astype("<i8", copy=False).tobytes())
        return x, y

    def hashes(self):
        return dict(zip(("starts", "inputs", "targets"), (h.hexdigest() for h in self.hashers)))

    def advance(self, end):
        require(self.step < end <= self.cfg.steps, "Invalid step")
        t, cpu = time.perf_counter(), time.process_time()
        for _ in range(self.step, end):
            starts = torch.randint(len(self.windows), (self.cfg.batch_size,), generator=self.sampler)
            self.offsets.append(starts.tolist())
            x, y = self.batch(starts)
            self.opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.model(x).flatten(0, 1), y.reshape(-1))
            loss.backward()
            blocks = block_gradients(self.model) if self.diagnostics else []
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip_norm,
                                                  error_if_nonfinite=True)
            lr = self.opt.param_groups[0]["lr"]
            require(all(g["lr"] == lr == self.cfg.learning_rate for g in self.opt.param_groups),
                    "Learning rate changed")
            self.opt.step()
            self.history.append([loss.item(), norm.item(), lr, *blocks])
        self.wall += time.perf_counter() - t
        self.cpu += time.process_time() - cpu

    def measure(self, main, previous, target=None):
        tick = time.perf_counter()
        cfg = self.cfg
        tokens = self.step * cfg.model.context * cfg.batch_size
        actual = tokens * flops(cfg.model.layers)
        goal = target * 512 * flops(6) if target else None
        val = evaluate(self.model, self.val, cfg.batch_size)
        require(val["targets"] == len(self.val) - 1 and math.isfinite(val["perplexity"]),
                "Invalid validation")
        row = {
            "step": self.step, "main": main, "tokens": tokens,
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "flops": actual, "target_gpt6_step": target, "target_flops": goal,
            "flops_error_pct": 100*(actual-goal)/goal if goal else None,
            "train_wall_s": self.wall, "train_cpu_s": self.cpu,
            "lr": self.opt.param_groups[0]["lr"], "validation": val,
            "data_sha256": self.hashes(),
        }
        if main:
            probe = self.train[:PLAN["probe_targets"]+1]
            row["train_probe"] = evaluate(self.model, probe, cfg.batch_size)
            if self.diagnostics:
                count = cfg.batch_size * cfg.model.context
                row["activations"] = activations(self.model, probe[:count].view(cfg.batch_size, -1))
            interval = self.history[previous:]
            row["train_loss_interval"] = sum(x[0] for x in interval)/len(interval) if interval else None
            last = self.history[-100:]
            row["train_loss_last100"] = sum(x[0] for x in last)/len(last) if last else None
        self.eval_wall += time.perf_counter() - tick
        row["eval_wall_s"] = self.eval_wall
        row["peak_working_set_bytes"] = getattr(psutil.Process().memory_info(), "peak_wset", None)
        return row

    def save(self, path):
        tick = time.perf_counter()
        meta = {"format": "phase1_5_v1", **signature(self.cfg), "step": self.step,
                "next_step": self.step+1, "sampler_hashes": self.hashes(),
                "diagnostics": self.diagnostics}
        state = {"metadata": meta, "model": self.model.state_dict(), "optimizer": self.opt.state_dict(),
                 "torch_rng": torch.get_rng_state(), "sampler": self.sampler.get_state(),
                 "offsets": self.offsets, "history": self.history,
                 "clocks": [self.wall, self.cpu, self.eval_wall]}
        with path.open("xb") as stream:
            torch.save(state, stream)
        receipt = {**meta, "sha256": digest(path), "save_wall_s": time.perf_counter()-tick}
        write(path.with_suffix(".json"), receipt)
        return receipt

    def restore(self, path, step):
        require(not self.step, "Restore into a fresh trainer")
        state = checked(path, self.cfg, step)
        require(state["metadata"]["diagnostics"] == self.diagnostics, "Diagnostics mismatch")
        self.model.load_state_dict(state["model"], strict=True)
        self.opt.load_state_dict(state["optimizer"])
        self.offsets, self.history = state["offsets"], state["history"]
        for expected in self.offsets:
            starts = torch.randint(len(self.windows), (self.cfg.batch_size,), generator=self.sampler)
            require(starts.tolist() == expected, "Sampler replay mismatch")
            self.batch(starts)
        require(self.hashes() == state["metadata"]["sampler_hashes"]
                and torch.equal(self.sampler.get_state(), state["sampler"]), "Sampler drift")
        self.wall, self.cpu, self.eval_wall = state["clocks"]
        self.sampler.set_state(state["sampler"])
        torch.set_rng_state(state["torch_rng"])


def checked(path, cfg, step):
    receipt = load(path.with_suffix(".json"))
    require(digest(path) == receipt.pop("sha256"), "Checksum mismatch")
    receipt.pop("save_wall_s")
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["metadata"] == receipt and receipt["format"] == "phase1_5_v1"
            and all(receipt[k] == v for k, v in signature(cfg).items())
            and receipt["next_step"] == step+1
            and receipt["step"] == len(state["history"]) == len(state["offsets"]) == step,
            "Metadata mismatch")
    opt = state["optimizer"]
    require(all(g["lr"] == cfg.learning_rate and g["betas"] == (0.9, 0.95)
                for g in opt["param_groups"]) and len(opt["state"]) == (len(state["model"]) if step else 0)
            and all(p["step"].item() == step for p in opt["state"].values()), "Optimizer mismatch")
    return state


def reference_check(runner, point):
    cfg = runner.cfg
    ref = next(r for r in FROZEN["references"] if r["seed"] == cfg.seed and
               r["depth"] == cfg.model.layers)
    directory = Path(f"runs/phase1-scaling/depth{cfg.model.layers}-seed{cfg.seed}")
    original = load(directory/"metrics.json")
    saved = next(p for p in original["curve"] if p["step"] == point["step"])
    require(point["validation"] == saved["validation"] and point["train_probe"] == saved["train_probe"]
            and point["train_loss_last100"] == saved["train_interval_loss"], "Phase I score mismatch")
    if point["step"] == 400:
        path = directory/"model.pt"
        require(digest(path) == ref["checkpoint_sha256"] and
                ref["target_stream_sha256"] == point["data_sha256"]["targets"], "Phase I hash mismatch")
        ref_state = torch.load(path, weights_only=True, map_location="cpu")["state_dict"]
        actual = runner.model.state_dict()
        require(actual.keys() == ref_state.keys() and all(torch.equal(t, ref_state[k])
                for k, t in actual.items()), "Phase I weights mismatch")
        return len(actual)
    return 0
