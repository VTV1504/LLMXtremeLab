"""Pinned experimental matrix and artifact helpers."""

import json
from dataclasses import asdict
from pathlib import Path

from gpt_baseline.experiment import RunConfig, digest

PLAN_FILE = Path("configs/phase1_5/approved.json")
SNAPSHOT = Path("runs/phase1_5/phase1-frozen")
MANIFEST = Path("docs/phase1_5/experiment_manifest.json")


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, obj):
    raw = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(raw + "\n")


PLAN = load(PLAN_FILE)
BASE = load(PLAN["reference"])
FROZEN = load(MANIFEST)["frozen_phase_I"]


def flops(depth):
    d, t, v = 128, 128, 256
    return 6 * (depth * (12*d*d + 2*t*d) + d*v)


def matches(depth):
    return {round(k * flops(6) / flops(depth)): k for k in PLAN["B"]["matched_gpt6_steps"]}


def name(group, depth, seed, lr):
    return f"{group}-d{depth}-s{seed}-lr{round(lr*10000):02d}"


def matrix():
    b, c = PLAN["B"], PLAN["C"]
    items = [("B", d, s, b["lr"]) for s, order in b["seed_and_depth_order"] for d in order]
    items += [("C", d, c["seed"], lr) for lr in c["learning_rates"] if lr != b["lr"]
              for d in c["depths"]]
    jobs = {}
    for group, depth, seed, lr in items:
        cfg = RunConfig.parse({**BASE, "seed": seed, "learning_rate": lr,
                               "steps": PLAN[group]["steps"][-1],
                               "model": {**BASE["model"], "layers": depth}})
        jobs[name(group, depth, seed, lr)] = cfg
    require(len(jobs) == len(items) == 16 and sum(c.steps for c in jobs.values()) == 52000,
            "Unexpected study size")
    return jobs


def source_hashes():
    paths = sorted(Path("phase1_5").glob("*.py"))
    return {p.as_posix(): digest(p) for p in paths if p.name in
            {"protocol.py", "engine.py", "execute.py", "diagnostics.py", "__init__.py"}}


def signature(cfg):
    return {"config": asdict(cfg), "plan_sha256": digest(PLAN_FILE),
            "sources": source_hashes(), "protocol": FROZEN["protocol"]["protocol"],
            "corpus_sha256": FROZEN["protocol"]["corpus_sha256"]}
