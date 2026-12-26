"""Phase I.5 summaries. No interpolation, model selection or training."""

import argparse
import csv
import math
import statistics as st
import time
from collections import defaultdict
from pathlib import Path

from .protocol import PLAN, load, matrix, name, require, write
from .engine import checked
from .execute import schedule
from .verify import verify_all

DEPTHS = (2, 4, 6, 8)
SEEDS = (42, 43, 44)
MEASURES = ["bpb", "val_ce", "perplexity", "probe_ce", "train100", "wall_s", "cpu_s"]


def export(path, rows):
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for key, values in sorted(groups.items()):
        yield dict(zip(keys, key)), values


def summarize(rows, columns):
    output = {}
    for k in columns:
        values = [r[k] for r in rows if r[k] is not None]
        output[k] = st.mean(values) if values else None
        output[k+"_sd"] = st.stdev(values) if len(values) > 1 else None
    return output


def summarise_b(points):
    result = []
    for _, values in grouped([p for p in points if p["group"]=="B"], ["depth","step"]):
        require(sorted(v["seed"] for v in values)==list(SEEDS), "Require all paired seeds")
        info = {k: values[0][k] for k in ("depth","step","main","match","tokens","params",
                                                   "flops","target_flops","error_pct")}
        result.append({**info, **summarize(values, MEASURES)})
    return result


def paired(points):
    results = []
    for basis, field, flag in [("tokens", "step", "main"), ("compute", "match", "match")]:
        selected = [r for r in points if r["group"]=="B" and r[flag]]
        for key, items in grouped(selected, [field]):
            index = {(r["depth"], r["seed"]):r for r in items}
            require(len(index)==len(items)==12, "Unpaired observations")
            for ref in (2,6):
                for d in DEPTHS:
                    if d == ref:
                        continue
                    diffs = [index[d,s]["bpb"]-index[ref,s]["bpb"] for s in SEEDS]
                    results.append({"basis":basis, "anchor_step":key[field], "depth":d,
                                    "reference":ref, "step":index[d,42]["step"],
                                    "ref_step":index[ref,42]["step"],
                                    **{f"delta_{s}":v for s,v in zip(SEEDS,diffs)},
                                    "mean":st.mean(diffs), "sample_sd":st.stdev(diffs),
                                    "lower_count":sum(x<0 for x in diffs)})
    return results


def frontier(rows, cost):
    return [r for r in rows if not any(
        q[cost] <= r[cost] and q["bpb"] <= r["bpb"] and
        (q[cost] < r[cost] or q["bpb"] < r["bpb"]) for q in rows)]


def frontiers(points, means):
    result = []
    for group, seed, candidates in [
        ("B","mean",means),
        *(("B",s,[r for r in points if r["group"]=="B" and r["seed"]==s]) for s in SEEDS),
        ("C",42,[r for r in points if r["group"]=="C"]),
    ]:
        positive = [r for r in candidates if r["step"]>0]
        for cost in ("params","flops","wall_s"):
            groups = ([rows for _,rows in grouped([r for r in positive if r["main"]],["step"])]
                      if cost=="params" else [positive])
            for rows in groups:
                efficient = frontier(rows, cost)
                for r in rows:
                    result.append({"group":group,"seed":seed,"cost_metric":cost,"cost":r[cost],
                                   "depth":r["depth"],"lr":r.get("lr",.001),"step":r["step"],
                                   "bpb":r["bpb"],"efficient":r in efficient})
    return result


def stats_gradients(segment):
    values = sorted(r[1] for r in segment)
    return {"grad_median":st.median(values), "grad_p95":values[math.ceil(len(values)*.95)-1],
            "grad_max":max(values), "clip_rate":st.mean(float(v>1.) for v in values)}


def analyze(root, out):
    start = time.perf_counter()
    require(not out.exists(), "New report directory required")
    audit = verify_all(root)
    out.mkdir(parents=True)
    points, layers, jobs, steps_log, intervals = [], [], [], [], []
    for key,cfg in matrix().items():
        folder = root/key
        depth = cfg.model.layers
        base = {"group":key[0],"job":key,"depth":depth,"seed":cfg.seed,"lr":cfg.learning_rate}
        inference, result = load(folder/"inference.json"), load(folder/"result.json")
        history = checked(folder/f"step-{cfg.steps}.pt",cfg,cfg.steps)["history"]
        jobs.append({**base,"tokens":result["tokens"],"flops":flops_for(depth,result["tokens"]),
                     "wall_s":result["train_wall_s"], "cpu_s":result["train_cpu_s"],
                     "elapsed_s":result["elapsed_s"],"eval_s":result["eval_wall_s"],
                     "write_s":result["save_wall_s"],
                     "tokens_s":result["tokens"]/result["train_wall_s"],
                     "train_mib":result["peak_bytes"]/2**20,
                     "inference_mib":inference["process_peak_bytes"]/2**20,
                     "forward_ms":inference["forward"]["median_ms"],
                     "forward_p95_ms":inference["forward"]["p95_ms"],
                     "generation_bytes_s":inference["greedy_32"]["tokens_s"],
                     **stats_gradients(history)})
        for k, (loss, grad, lr, *blocks) in enumerate(history,1):
            steps_log.append({**base,"step":k,"train_ce":loss,"global_grad":grad,
                              **{f"grad_{i+1}":blocks[i] if i < depth else None for i in range(8)}})
        for end in range(100,cfg.steps+1,100):
            chunk = history[end-100:end]
            intervals.append({**base,"step":end,"train_ce":st.mean(row[0] for row in chunk),
                              **stats_gradients(chunk)})
        previous = 0
        for step,main,match in schedule(cfg,key[0]):
            p = load(folder/f"point-{step}.json")
            v = p["validation"]
            point = {**base, "reused":False, "step":step, "main":main,"match":match,
                     "tokens":p["tokens"], "flops":p["flops"],"target_flops":p["target_flops"],
                     "error_pct":p["flops_error_pct"], "params":p["parameters"],
                     "wall_s":p["train_wall_s"],"cpu_s":p["train_cpu_s"],"elapsed_s":p["elapsed_s"],
                     "bpb":v["bits_per_byte"],"perplexity":v["perplexity"],"val_ce":v["nats_per_byte"],
                     "probe_ce":p.get("train_probe",{}).get("nats_per_byte"),
                     "train100":p.get("train_loss_last100"), "train_interval":p.get("train_loss_interval"),
                     "checkpoint_sha256":p.get("checkpoint_sha256")}
            points.append(point)
            if main:
                for i,a in enumerate(p["activations"]):
                    layers.append({**base,"step":step,"layer":i+1, **a,
                                   "mean_preclip_grad":st.mean(r[i+3] for r in history[previous:step])
                                   if step else None})
                previous = step
            if key.startswith("B") and depth in (2,6) and cfg.seed==42 and step in PLAN["C"]["steps"]:
                points.append({**point,"group":"C","reused":True,"match":None,"target_flops":None,
                               "error_pct":None})
    means = summarise_b(points)
    comparisons = paired(points)
    pilot = [p for p in points if p["group"]=="C" and p["step"]==1000]
    lookup = {(r["depth"],r["lr"]):r["bpb"] for r in pilot}
    lr_effects = []
    baseline = lookup[6,.001]-lookup[2,.001]
    for lr in PLAN["C"]["learning_rates"]:
        gap = lookup[6,lr]-lookup[2,lr]
        lr_effects.append({"lr":lr,"bpb2":lookup[2,lr],"bpb6":lookup[6,lr],
                           "change2":lookup[2,lr]-lookup[2,.001],"change6":lookup[6,lr]-lookup[6,.001],
                           "gap6_minus_2":gap,"interaction":gap-baseline})
    require(len(means)==42 and len(points)==162 and len(steps_log)==52000 and len(pilot)==6,
            "Incomplete outputs")
    tables = {"curves":points,"means":means,"paired":comparisons,
              "pareto":frontiers(points,means),"pilot":lr_effects,"layers":layers,
              "runs":jobs,"gradients":steps_log,"intervals":intervals}
    for key,rows in tables.items():
        export(out/f"{key}.csv",rows)
    summary = {"verified":audit, "execution":load(root/"complete.json"),
               "costs":{k:sum(j[k] for j in jobs) for k in
                        ("tokens","flops","wall_s","cpu_s","eval_s","write_s","elapsed_s")},
               "counts":{k:len(rows) for k,rows in tables.items()},
               "analysis_elapsed_s":time.perf_counter()-start}
    write(out/"summary.json",summary)
    print(summary)


def flops_for(depth,tokens):
    from .protocol import flops
    return flops(depth)*tokens


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    analyze(args.root,args.out)
