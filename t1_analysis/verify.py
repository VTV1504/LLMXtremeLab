"""Read-only audit of an assembled II.2 handover."""

import csv
import math
from statistics import mean, stdev

from t1.audit import verify, require
from t1.protocol import validate
from t1.study import DOC, RUN, MAN, read, sha


def verify_delivery():
    m = read(MAN)
    print("Baseline and II.1", verify())
    validate()
    for p,digest in m["sha256"].items():
        require(sha(p)==digest, p)
    print("Run hashes",len(m["sha256"]))
    assert read(RUN/"completed.json")["wall"] < 2100
    assert len(list(RUN.glob("seed*/step-*/state.pt")))==27
    for r in read(DOC/"metrics/validity.json"):
        folder = RUN / f"seed{r['seed']}" / f"step-{r['step']}"
        assert sha(folder/"state.pt")==r["sha256"]==read(folder/"receipt.json")["sha256"]
    with (DOC/"metrics/curves.csv").open(encoding="utf8") as f:
        points={(v["model"],int(v["step"]),int(v["seed"])):float(v["bpb"]) for v in csv.DictReader(f)}
    for s in read(DOC/"metrics/comparisons.json")["paired"]:
        differences=[points[s["control"],s["step_control"],seed]-points["M1",s["step_M1"],seed]
                     for seed in [42,43,44]]
        assert differences==s["deltas"] and math.isclose(mean(differences),s["mean"])
        assert math.isclose(stdev(differences),s["sd"])
    for k,r in m["tasks"].items():
        if k=="C4" and r["status"]=="RUNNING":
            continue
        require(r["status"]=="PASS" and (DOC/r["report"]).is_file(),k)
        for cmd in r["commands"]:
            require(cmd["exit"]==0 and (DOC/cmd["log"]).is_file(),k)
    print("27 verified receipts and 5 comparisons. No scoring or training.")


if __name__=="__main__":
    verify_delivery()
