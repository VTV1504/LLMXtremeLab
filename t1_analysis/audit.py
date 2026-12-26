"""Verify the published records against the stored bundles and paired streams."""

import json
import math
from pathlib import Path

from gpt_baseline.data import load_data
from t1.adapter import Adapter
from t1.audit import require, verify
from t1.checkpoint import checked, replay
from t1.protocol import SEEDS, STEPS, baseline, validate
from t1.study import DOC, MAN, RUN, read, sha, write


def scores(v):
    ce = v["nats_per_byte"]
    require(v["targets"] == 55769 and math.isclose(ce/math.log(2),v["bits_per_byte"],rel_tol=1e-12)
            and math.isclose(2**v["bits_per_byte"],v["perplexity"],rel_tol=1e-12)
            and math.isclose(math.exp(ce),v["perplexity"],rel_tol=1e-12),"Invalid scores")


def run():
    spec=validate()
    manifest=read(MAN)
    print("Protected",verify())
    for path,h in manifest["sha256"].items():
        require(sha(path)==h, path)
    results=[]
    train,val=load_data()
    for seed in SEEDS:
        a=Adapter(train,val,seed)
        path=RUN/f"seed{seed}"
        summary=read(path/"summary.json")
        rows=[json.loads(line) for line in (path/"steps.jsonl").read_text().splitlines()]
        require(len(rows)==4000 and summary["seed"]==seed,"Wrong seed/steps")
        require([p["step"] for p in summary["points"]]==list(STEPS),"Schedule")
        for i,row in enumerate(rows,1):
            require(row["step"]==i and row["labels"]==i*512 and row["lr"]==.001 and
                    row["clipped"]==(row["preclip"]>1) and
                    all(math.isfinite(v) for v in [row["loss"],row["preclip"],row["update_l2"],*row["block_norms"]]),
                    "Bad history")
        for j,pt in enumerate(summary["points"]):
            i=pt["step"]
            folder=path/f"step-{i}"
            saved=checked(folder,a,i)
            replay(saved,a)
            require(saved["history"]==rows[:i] and saved["points"]==summary["points"][:j+1],"Log mismatch")
            require(pt["seed"]==seed and pt["labels"]==saved["labels"]==i*512 and saved["parent"] is None,"Identity")
            require(dict(pt,checkpoint=sha(folder/"state.pt"))==read(path/f"point-{i}.json"),"Point receipt")
            scores(pt["validation"])
            refs=[]
            for depth in (2,6):
                ref=baseline(depth,seed,i)
                if ref.exists():
                    point=read(ref)
                    require(point["data_sha256"]==saved["hashes"] and point["tokens"]==i*512,"Paired stream")
                    scores(point["validation"])
                    refs.append(depth)
            require(refs==([6] if i==1300 else [2,6]),"Unexpected matched points")
            results.append(dict(seed=seed,step=i,paired=refs,labels=pt["labels"],valid=True,
                                sha256=sha(folder/"state.pt"),**pt["validation"]))
        print(seed,len(rows),summary["times"],summary["resources"],results[-1])
    require(len(results)==27 and len(list(RUN.glob("seed*/step-*/receipt.json")))==27,"Bundle count")
    write(DOC/"metrics/validity.json",results)


if __name__=="__main__":
    run()
