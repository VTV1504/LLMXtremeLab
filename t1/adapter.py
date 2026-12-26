"""T1 optimizer and read-only probes. Training is only entered by the gated runner."""

import argparse
import hashlib
import math
import time
from dataclasses import asdict, replace

import torch
from torch.nn import functional as F

from gpt_baseline.experiment import RunConfig, evaluate, setup
from gpt_baseline.model import GPT
from recursive_gpt import Recurrence, RecursiveGPT
from recursive_gpt.diagnostics import Trace, interference
from .audit import require, resources
from .protocol import SEEDS, SCHEDULE, validate


def cross_entropy(logits, y):
    return F.cross_entropy(logits.flatten(0, 1), y.reshape(-1))


class Stream:
    def __init__(self, data, cfg):
        self.rng = torch.Generator().manual_seed(cfg.seed)
        self.windows = data.unfold(0, cfg.model.context + 1, 1)
        self.batch_size = cfg.batch_size
        self.offsets = []
        self.digests = {k: hashlib.sha256() for k in ("starts", "inputs", "targets")}

    def draw(self):
        offsets = torch.randint(len(self.windows), (self.batch_size,), generator=self.rng)
        self.offsets.append(offsets.tolist())
        batch = self.windows[offsets]
        x, y = batch[:, :-1], batch[:, 1:]
        for digest, tensor in zip(self.digests.values(), (offsets, x, y), strict=True):
            digest.update(tensor.numpy().astype("<i8", copy=False).tobytes())
        return x, y

    def hashes(self):
        return {k: v.hexdigest() for k, v in self.digests.items()}


class Adapter:
    def __init__(self, train, validation, seed, *, fixture=False):
        spec = validate()
        require(seed in SEEDS, "Unknown seed")
        self.cfg = cfg = RunConfig.parse(dict(spec["config"], seed=seed))
        self.fixture = fixture
        if not fixture:
            require((len(train), len(validation)) == (1003854, 55770), "Invalid split")
        setup(cfg)
        self.model = RecursiveGPT(cfg.model, Recurrence(**SCHEDULE))
        require(sum(p.numel() for p in self.model.parameters()) == spec["parameters"], "Wrong N")
        self.groups = [[k for k, p in self.model.named_parameters() if (p.ndim >= 2) == matrix]
                       for matrix in (True, False)]
        self.opt = torch.optim.AdamW([
            dict(params=[self.model.get_parameter(k) for k in names], weight_decay=decay)
            for names, decay in zip(self.groups, (cfg.weight_decay, 0.), strict=True)
        ], lr=cfg.learning_rate, betas=tuple(spec["betas"]), eps=spec["eps"])
        self.stream = Stream(train, cfg)
        self.train, self.val = train, validation
        self.history, self.points = [], []
        self.times = dict(train=0., cpu=0., evaluation=0., probes=0., checkpoint=0.)
        self.parent = None

    @property
    def step(self):
        return len(self.history)

    def update(self):
        start, cpu = time.monotonic(), time.process_time()
        require(self.step < self.cfg.steps and self.model.training, "Invalid training state")
        x, y = self.stream.draw()
        self.opt.zero_grad(set_to_none=True)
        loss = cross_entropy(self.model(x), y)
        require(math.isfinite(loss.item()), "Nonfinite CE")
        loss.backward()
        blocks = [torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in b.parameters()])).item()
                  for b in self.model.blocks]
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip_norm,
                                              error_if_nonfinite=True).item()
        require(all(g["lr"] == self.cfg.learning_rate for g in self.opt.param_groups), "LR mismatch")
        with torch.no_grad():
            before = torch.nn.utils.parameters_to_vector(self.model.parameters())
            self.opt.step()
            delta = (torch.nn.utils.parameters_to_vector(self.model.parameters()) - before).norm().item()
        require(math.isfinite(delta), "Nonfinite weights")
        wall = time.monotonic() - start
        self.times["train"] += wall
        self.times["cpu"] += time.process_time() - cpu
        row = dict(step=self.step+1, loss=loss.item(), lr=self.cfg.learning_rate, preclip=norm,
                   clipped=norm > self.cfg.clip_norm, labels=512*(self.step+1), block_norms=blocks,
                   update_l2=delta, seconds=wall)
        self.history.append(row)
        return row

    def evaluate(self):
        start = time.monotonic()
        metrics = evaluate(self.model, self.val, self.cfg.batch_size)
        require(metrics["targets"] == len(self.val)-1 and all(math.isfinite(v) for v in metrics.values()),
                "Invalid evaluation")
        train_probe = evaluate(self.model, self.train[:8193], self.cfg.batch_size)
        self.times["evaluation"] += time.monotonic()-start
        return dict(seed=self.cfg.seed, step=self.step, labels=self.step*512,
                    stream=self.stream.hashes(), validation=metrics, train_probe=train_probe,
                    train_wall_s=self.times["train"], peak=resources()["peak"])

    def probe(self, gradient=False):
        start = time.monotonic()
        mode = self.model.training
        x = self.val[:512].view(4, 128)
        y = self.val[1:513].view(4, 128)
        try:
            self.model.eval()
            with torch.random.fork_rng(devices=[]):
                trace = Trace()

                def observe(r, physical, call, a, b, first):
                    trace(r, physical, call, a, b, first)
                    if first is not None:
                        logits = F.linear(self.model.norm(b), self.model.token.weight)
                        trace.rounds[-1]["bpb"] = cross_entropy(logits, y).item()/math.log(2)

                with torch.no_grad():
                    self.model(x, trace=observe)
                require(all(r["finite"] for r in trace.blocks+trace.rounds)
                        and all(math.isfinite(r["bpb"]) for r in trace.rounds), "Nonfinite probe")
                out = dict(rounds=trace.rounds, blocks=trace.blocks, labels=512)
                if gradient:
                    out["gradient"] = gradient_probe(self.model, x, y)
                return out
        finally:
            self.model.train(mode)
            self.times["probes"] += time.monotonic()-start


def gradient_probe(model, x, y):
    flat = GPT(replace(model.config, layers=6)).eval()
    for i, block in enumerate(flat.blocks):
        block.load_state_dict(model.blocks[i % 2].state_dict())
    for k in ("token", "position", "norm"):
        getattr(flat, k).load_state_dict(getattr(model, k).state_dict())
    shared, copies = model(x), flat(x)
    require(torch.equal(shared, copies), "Flattened logits changed")
    gradients = torch.autograd.grad(cross_entropy(shared, y), tuple(model.parameters()))
    cross_entropy(copies, y).backward()
    max_error = 0.
    for (k, _), grad in zip(model.named_parameters(), gradients, strict=True):
        if k.startswith("blocks."):
            _, i, key = k.split(".", 2)
            summed = torch.stack([flat.blocks[j].get_parameter(key).grad for j in range(int(i),6,2)]).sum(0)
            max_error = max(max_error, (summed-grad).abs().max().item())
            torch.testing.assert_close(grad, summed, atol=1e-6, rtol=1e-5)
        else:
            require(torch.equal(grad, flat.get_parameter(k).grad), "Unshared gradient mismatch")
    stats = [interference([torch.cat([p.grad.flatten() for p in flat.blocks[j].parameters()])
                           for j in range(i,6,2)]) for i in range(2)]
    return dict(max_error=max_error, blocks=stats)


def synthetic():
    return Adapter(torch.arange(129) % 7, torch.arange(513) % 7, 42, fixture=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke"])
    parser.parse_args()
    a = synthetic()
    first = a.evaluate()
    for _ in range(20):
        a.update()
    last = a.evaluate()
    print(first, last, a.history[-1], a.times, resources())
    require(last["validation"]["bits_per_byte"] < first["validation"]["bits_per_byte"] / 2, "Tiny overfit")
