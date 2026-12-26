"""Construct and validate the immutable T1 contract."""

import math
from dataclasses import asdict
from pathlib import Path

from phase1_5.protocol import PLAN, matrix, matches, flops
from .audit import SNAP, PROMPT, require
from .study import DOC, RUN, ID, read, sha, write

LOCK = DOC / "protocol_lock.json"
SEEDS = (42, 43, 44)
STEPS = (0, 100, 200, 300, 400, 1000, 1300, 2000, 4000)
SCHEDULE = dict(prelude=0, core=2, coda=0, rounds=3)


def baseline(depth, seed, step):
    return Path(f"runs/phase1_5/calibration/B-d{depth}-s{seed}-lr10/point-{step}.json")


def expected():
    jobs = matrix()
    cfg = asdict(jobs["B-d2-s42-lr10"])
    cfg.pop("seed")
    require(cfg==dict(model=dict(context=128,width=128,layers=2,heads=4,dropout=.1),
                      threads=4,steps=4000,batch_size=4,learning_rate=.001,weight_decay=.1,clip_norm=1.),"Baseline drift")
    require(tuple(sorted(set(PLAN["B"]["steps"] + [1300])))==STEPS and
            matches(2)=={1147:400,2867:1000,3727:1300} and (flops(2), flops(6))==(2949120,8454144),"Schedule or cost")
    return dict(schema="t1-v1",run=ID,output=RUN.as_posix(),request=sha(PROMPT),snapshot=sha(SNAP),
                config=cfg,seeds=list(SEEDS),milestones=list(STEPS),recurrence=SCHEDULE,
                physical=2,effective=6,parameters=443648,initialization="physical",projection_sigma=.01,
                dtype="float32",device="cpu",tied=True,optimizer="AdamW",betas=[.9,.95],eps=1e-8,
                decay="ndim>=2",schedule="constant",loss="mean CE",clip="global L2 before step",
                data=read("baseline_manifest.json")["data"],sampler="CPU randint with replacement, own generator per seed, little-endian int64 starts/X/Y",
                labels_per_step=512,labels_per_seed=2048000,total_labels=6144000,train_probe=8192,
                metrics=dict(bpb="CE/ln(2)",ppl="exp(CE)",delta="control_bpb - M1_bpb",
                             primary="GPT2 step 4000 vs M1 step 4000, paired mean",threshold=.02,
                             secondary="GPT6 step 4000, GPT2 closest saved checkpoint, supplementary directly scored points",
                             aggregation="paired by seed, mean, sample SD, min, max, signs"),
                cost=dict(forward="2*(L*(12*d^2+2*T*d)+d*V)",train_factor=3,train_flops=flops(6),
                          comparison_flops=flops(2),matched_steps=[[400,1147],[1000,2867],[1300,3727]]),
                diagnostics=dict(hidden=[0,400,2000,4000],gradient=[0,4000],
                                 fixture="validation[0:513], 4 windows, starts 0/128/256/384",
                                 labels=512,eps=1e-12,reduce="feature L2 then mean over positions, CE mean over labels",
                                 gradient_atol=1e-6,gradient_rtol=1e-5,dropout=False),
                time=dict(seconds=2100,reserve=120,clock="monotonic from B1, inclusive",window=100),
                min_free=dict(ram=2**31,disk=2**30))


def validate(lock=LOCK):
    spec = read(lock)
    require(spec==expected() and sha(lock)==(DOC/"protocol.sha256").read_text().strip(),"Unapproved T1 configuration")
    return spec


if __name__ == "__main__":
    spec=expected()
    for seed in SEEDS:
        for d in [2,6]:
            job=asdict(matrix()[f"B-d{d}-s{seed}-lr10"])
            require(job=={**spec["config"],"model":{**spec["config"]["model"],"layers":d},"seed":seed},"Run config")
            for i in sorted(set(PLAN["B"]["steps"]) | set(matches(d))):
                p=baseline(d,seed,i)
                v=read(p)
                ck=p.with_name(f"step-{i}.pt")
                require(v["step"]==i and v["tokens"]==i*512 and v["validation"]["targets"]==55769,"Observation")
                if i in PLAN["B"]["steps"]:
                    require(ck.is_file() and read(ck.with_suffix(".json"))["sha256"]==sha(ck),"Reference receipt")
                print(p, "checkpoint" if ck.exists() else "metric only")
    require(not RUN.exists(),"Output exists")
    write(LOCK,spec)
    write(DOC/"protocol.sha256",sha(LOCK))
    print("Locked",sha(LOCK), "GPT2 equivalent",4000*flops(6)/flops(2))
    validate()
