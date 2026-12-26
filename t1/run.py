"""One monotonic T1 budget and sequential execution. No implicit retries."""

import argparse
import json
import math
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch

from gpt_baseline.data import load_data
from .adapter import Adapter
from .audit import require, resources, verify
from .checkpoint import Writer, checked, sources
from .protocol import LOCK, SEEDS, STEPS, baseline, validate
from .study import DOC, MAN, RUN, begin, execute, finish, now, read, write


class Budget:
    def __init__(self, start):
        self.start = start

    def elapsed(self):
        return time.monotonic() - self.start

    def available(self):
        return 2100 - self.elapsed() - 120

    def check(self, cost):
        require(0 <= self.elapsed() and math.isfinite(cost) and self.available() >= cost,
                f"Time budget: need {cost:.2f}s, usable {self.available():.2f}s")

    def monitor(self):
        stats = resources()
        require(stats["ram"] >= 2**31 and stats["disk"] >= 2**30, "Insufficient RAM or disk")
        return stats


def reserve(path):
    Path(path).mkdir(parents=True, exist_ok=False)


def guard(lock, output, fixture=False):
    if not fixture:
        validate(lock)
        require(Path(output)==RUN, "Output path not approved")
        require(read(MAN)["tasks"]["A5"]["gate"]=="GO", "Missing gate A")
    reserve(output)


def estimate(step_s, eval_s, save_s, updates, checkpoints, seeds):
    # One complete validation, fixed train probe and optional monitoring per point.
    return step_s*updates + checkpoints*(126*eval_s + save_s + 1.0) + seeds*12 + 12


def preflight(budget):
    validate()
    require(verify()>0, "Baseline integrity")
    require(torch.get_default_dtype()==torch.float32 and torch.get_num_threads()==4, "Wrong runtime")
    print(budget.monitor(), flush=True)
    with tempfile.TemporaryDirectory(dir=RUN) as name:
        a = Adapter(torch.arange(16385)%251, torch.arange(513)%251, 42, fixture=True)
        require(all(p.device.type=="cpu" and p.dtype==torch.float32 for p in a.model.parameters()),"Device")
        writer = Writer(Path(name)/"probe")
        updates, evals, saves = [], [], []
        for _ in range(3):
            a.update()
        for i in range(40):
            budget.check(1)
            t = time.monotonic()
            a.update()
            updates.append(time.monotonic()-t)
            if i in (10,20,39):
                t = time.monotonic()
                writer.publish(a)
                saves.append(time.monotonic()-t)
        from gpt_baseline.experiment import evaluate
        for _ in range(20):
            t = time.monotonic()
            evaluate(a.model,a.val,4)
            evals.append(time.monotonic()-t)
    rates = [statistics.mean(seq) for seq in (updates,evals,saves)]
    forecast = estimate(*rates,12000,27,3)
    report = dict(rates=rates, updates=updates, evaluations=evals, saves=saves,
                  total_s=budget.elapsed()+forecast, remaining_s=budget.available(),
                  forecast=forecast, resources=budget.monitor(), sources=sources())
    write(RUN/"calibration.json", report)
    print(report, flush=True)
    budget.check(forecast)


def measure(a, budget, spec, cost, future):
    budget.check(cost)
    point = a.evaluate()
    step = a.step
    require(point["validation"]["targets"]==55769, "Wrong validation count")
    for depth in ([6] if step==1300 else [2,6]):
        ref = read(baseline(depth,a.cfg.seed,step))
        require(ref["data_sha256"]==point["stream"], "Unpaired data")
    diag = spec["diagnostics"]
    if step in diag["hidden"]:
        margin = budget.available()-future
        grad = step in diag["gradient"] and margin >= 2
        if margin >= 1:
            point["probe"] = a.probe(gradient=grad)
        else:
            point["skip_hidden"] = "budget"
        if not grad and step in diag["gradient"]:
            point["skip_grad"] = "budget"
    a.points.append(point)
    return point


def train_seed(seed, budget):
    require(seed in SEEDS, "Invalid seed")
    ix = SEEDS.index(seed)
    spec = validate()
    calibration = read(RUN/"calibration.json")
    require(calibration["sources"]==sources(), "Training source changed")
    budget.monitor()
    train, val = load_data()
    a = Adapter(train,val,seed)
    dst = RUN/f"seed{seed}"
    writer = Writer(dst)
    rates = calibration["rates"]
    done_s = sum(read(RUN/f"seed{s}"/"summary.json")["times"]["train"] for s in SEEDS[:ix])
    current = rates[0] if not ix else done_s/(ix*4000)
    milestone_cost = 126*rates[1]+rates[2]+1.
    saved = 0
    with (dst/"steps.jsonl").open("x",encoding="utf8") as log:
        for step in range(4001):
            if step:
                budget.check(max(.5, 2*current))
                row = a.update()
                log.write(json.dumps(row,allow_nan=False)+"\n")
            if step%100:
                continue
            log.flush()
            stats = budget.monitor()
            completed = ix*4000+step
            if completed:
                current = (done_s+a.times["train"])/completed
            forecast = estimate(current,rates[1],rates[2],12000-completed,27-ix*9-saved,3-ix)
            throughput = 51200/sum(r["seconds"] for r in a.history[-100:]) if step else 0.
            print(json.dumps(dict(seed=seed,step=step,elapsed=budget.elapsed(),forecast=forecast,
                                  usable=budget.available(),labels_s=throughput,**stats)), flush=True)
            if step in STEPS:
                point = measure(a,budget,spec,milestone_cost,forecast-milestone_cost)
                budget.check(max(.5,2*rates[2]))
                receipt = writer.publish(a)
                write(dst/f"point-{step}.json",dict(point,checkpoint=receipt["sha256"]))
                saved += 1
                print("validated",step,point["validation"],flush=True)
            # Optional diagnostics may be skipped before declaring infeasibility.
            budget.check(forecast-(27-ix*9-saved)-(milestone_cost if step in STEPS else 0))
    require(a.step==4000 and a.history[-1]["labels"]==2048000 and saved==9,"Incomplete seed")
    for i in STEPS:
        state = checked(dst/f"step-{i}",a,i)
        require(state["points"][-1] == a.points[STEPS.index(i)], "Point mismatch")
    budget.check(0)
    write(dst/"summary.json",dict(seed=seed,points=a.points,times=a.times,
                                 resources=budget.monitor(),budget_elapsed=budget.elapsed()))
    if seed==44:
        print("Protected files verified",verify(),flush=True)
        require(len(list(RUN.glob("seed*/step-*/receipt.json")))==27,"Incomplete study")
        budget.check(0)


def note(k, budget):
    if k == "B1":
        data = read(RUN/"calibration.json")
        a,b,c = data["rates"]
        return (f"Đã tạo calibration.json và đồng hồ chung. PASS gate A, hash, tài nguyên, ghi thư mục độc quyền. "
                f"Fixture tổng hợp riêng 3 warmup + 40 update gồm AdamW, mean {a*1000:.3f} ms/bước, eval 512 nhãn {b*1000:.3f} ms, "
                f"bundle {c:.3f} s. Tài nguyên byte {data['resources']}. Dự báo từ B1 {data['total_s']/60:.2f} phút so với 20,90–22,89 phút II.1. "
                "Giả định 126 batch đánh giá/mốc, dự phòng probe và overhead. Không tính là kết quả corpus. Chuyển seed 42.")
    seed = SEEDS[int(k[1])-2]
    result = read(RUN/f"seed{seed}"/"summary.json")
    lines = ["| Bước | Nhãn | BPB | PPL | Train s |","|---:|---:|---:|---:|---:|"]
    for p in result["points"]:
        v = p["validation"]
        lines.append(f"| {p['step']} | {p['labels']} | {v['bits_per_byte']:.6f} | {v['perplexity']:.5f} | {p['train_wall_s']:.2f} |")
    end = ("Đủ 12.000 bước, 6.144.000 nhãn và 27 checkpoint, không resume. Chuyển C1."
           if seed==44 else f"Chuyển seed {seed+1} từ đầu.")
    return ("PASS chín bundle, receipt, hash stream và 55.769 nhãn/mốc. Không cập nhật cấu hình. "
            f"Đã tạo {RUN.as_posix()}/seed{seed} gồm steps.jsonl, summary.json, point và bundle. "
            f"Thời gian giây {result['times']}, tài nguyên byte {result['resources']}. "
            "Số liệu validation, chưa suy luận về reasoning.\n\n"+"\n".join(lines)+"\n\n"+end)


def launch(lock, output):
    budget = Budget(time.monotonic())
    guard(lock,output)
    write(RUN/"timer.json",dict(start=budget.start,utc_local=now(),cap=2100))
    for k in ("B1","B2","B3","B4"):
        target = "hiệu chỉnh tài nguyên bằng fixture tổng hợp" if k=="B1" else f"train seed {SEEDS[int(k[1])-2]} từ đầu"
        begin(k,f"Mục tiêu {target}. Đầu vào lock T1 và snapshot. Lệnh dự kiến python -m t1.run --worker {k}. "
              "Yêu cầu đủ thời gian và tài nguyên, đúng hash và số mốc theo protocol, không mất hữu hạn. "
              "Rủi ro gồm chậm CPU, lỗi ghi đĩa, sai stream. Dừng an toàn nếu thiếu ngân sách.")
        rc = execute(k,["-u","-m","t1.run","--worker",k])
        if rc:
            log = read(MAN)["tasks"][k]["commands"][-1]["log"]
            finish(k,"Dừng an toàn. Xem "+log+" để biết lỗi. Không train thêm trước khi phân loại. "
                   "Giữ nguyên mọi bundle và log đã ghi.", "INCOMPLETE","NO-GO",budget.elapsed())
            return rc
        finish(k,note(k,budget),gate="COMPLETE" if k=="B4" else "PASS",budget=budget.elapsed())
        print("GATE",k,"PASS",budget.elapsed(),flush=True)
    write(RUN/"completed.json",dict(wall=budget.elapsed(),end=now(),interruptions=0))
    return 0


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--lock",type=Path,default=LOCK)
    parser.add_argument("--output",type=Path,default=RUN)
    parser.add_argument("--worker",choices=["B1","B2","B3","B4"])
    parser.add_argument("--fixture-guard",action="store_true")
    args=parser.parse_args()
    if args.fixture_guard:
        require(args.output!=RUN, "Use a disposable fixture path")
        guard(args.lock,args.output,True)
        return 0
    if not args.worker:
        return launch(args.lock,args.output)
    require(args.output==RUN and args.lock==LOCK,"Worker paths")
    m=read(MAN)
    require(m["tasks"][args.worker]["status"]=="RUNNING" and m["tasks"]["A5"]["gate"]=="GO","Worker gate")
    budget=Budget(read(RUN/"timer.json")["start"])
    budget.check(1)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if args.worker=="B1":
        preflight(budget)
    else:
        train_seed(SEEDS[int(args.worker[1])-2],budget)
    return 0


if __name__=="__main__":
    sys.exit(main())
