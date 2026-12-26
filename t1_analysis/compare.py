"""Paired endpoints and publication of plot inputs."""

import csv
import math
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from phase1_5.protocol import flops
from t1.protocol import SEEDS, baseline, validate
from t1.study import DOC, RUN, read, write

MET = DOC/"metrics"
FIG = DOC/"figures"
COLORS={"GPT 2":"#076b65","GPT 6":"#54729b","M1":"#c44424"}


def export(name, rows):
    with (MET/name).open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def style():
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":"#c3cdd2","axes.labelcolor":"#354d60","text.color":"#19354a",
                         "xtick.color":"#354d60","ytick.color":"#354d60","axes.titleweight":"bold",
                         "axes.titlelocation":"left","axes.titlepad":12,"font.size":10})


def draw(rows):
    style()
    fig, axes=plt.subplots(2,3,figsize=(16,8.8))
    fig.subplots_adjust(top=.83,bottom=.14,wspace=.32,hspace=.52,left=.065,right=.97)
    fig.suptitle("M1 và hai GPT đối chứng",x=.065,y=.969,ha="left",fontsize=21,fontweight="bold")
    fig.text(.065,.904,"Validation Tiny Shakespeare  /  Trung bình 3 seed  /  BPB thấp hơn tốt hơn",fontsize=12)
    panels=[("step","Bước cập nhật","01   Đường học đầy đủ"),("million","Triệu nhãn","02   Theo số nhãn từ bước 100"),
            ("tflop","TFLOP train ước tính","03   Theo chi phí từ bước 100"),
            ("wall","Giây train M1","04   Thời gian M1 từ bước 100"),
            ("params","Triệu tham số","05   Cùng 4.000 bước"),
            ("tflop","TFLOP train ước tính","06   Cùng ngân sách đến 5,63 TFLOP")]
    for j,(ax,(key,label,title)) in enumerate(zip(axes.flat,panels)):
        for model,color in COLORS.items():
            values=[r for r in rows if r["model"]==model and (j==0 or r["step"]>0)]
            if j==3 and model!="M1":
                continue
            if j==4:
                values=[r for r in values if r["step"]==4000]
            if j==5:
                values=[r for r in values if r["tflop"]<5.63]
            x=[r[key] for r in values]
            y=[r["bpb"] for r in values]
            ax.plot(x,y,color=color,label=model,lw=2,marker="o",ms=5 if j!=4 else 9)
            if j==4:
                ax.errorbar(x,y,yerr=[values[0]["sd"]],color=color,capsize=4)
                ax.annotate(f"{model}  {y[0]:.3f}",(x[0],y[0]),xytext=(-90 if model=="GPT 6" else 10,5),
                            textcoords="offset points",color=color,weight="bold")
                ax.set_xlim(.31,1.35)
                ax.set_ylim(2.72,2.99)
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.2)
        ax.set(title=title,xlabel=label,ylabel="BPB validation")
        ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",ncol=3,bbox_to_anchor=(.966,.95),frameon=False)
    fig.text(.065,.036,"Điểm là số đo trực tiếp. Đường nối để đọc xu hướng. Ô 05 hiển thị ±1 SD mẫu. Ô 04 tách M1 do cách đặt đồng hồ khác I.5.",fontsize=11)
    fig.savefig(FIG/"comparison.png",dpi=160)
    plt.close(fig)


def run():
    spec=validate()
    raw=[]
    for seed in SEEDS:
        for model in COLORS:
            if model=="M1":
                points=read(RUN/f"seed{seed}"/"summary.json")["points"]
                depth=6
            else:
                depth=int(model[-1])
                points=sorted([read(p) for p in baseline(depth,seed,0).parent.glob("point-*.json")],
                              key=lambda p:p["step"])
            for p in points:
                step=p["step"]
                v=p["validation"]
                assert v["targets"]==55769 and math.isclose(v["perplexity"],2**v["bits_per_byte"])
                raw.append(dict(model=model,seed=seed,step=step,labels=step*512,
                                params=1232128 if model=="GPT 6" else 443648,
                                flops=flops(depth)*step*512,wall=p["train_wall_s"],bpb=v["bits_per_byte"],
                                ce=v["nats_per_byte"],ppl=v["perplexity"]))
    export("curves.csv",raw)
    avg=[]
    for model in COLORS:
        for step in sorted({r["step"] for r in raw if r["model"]==model}):
            group=[r for r in raw if r["model"]==model and r["step"]==step]
            assert [r["seed"] for r in group]==list(SEEDS)
            avg.append(dict(model=model,step=step,million=step*512/1e6,params=group[0]["params"]/1e6,
                            tflop=group[0]["flops"]/1e12,sd=stdev(r["bpb"] for r in group),
                            **{k:mean(r[k] for r in group) for k in ("bpb","ce","ppl","wall")}))
    export("means.csv",avg)
    for r in avg:
        if r["step"]==4000:
            print(r)
    def find(model,seed,step):
        return next(r for r in raw if (r["model"],r["seed"],r["step"])==(model,seed,step))
    pairs=[]
    summaries=[]
    for model,a,b in [("GPT 2",4000,4000),("GPT 6",4000,4000)]+[
                        ("GPT 2",i,j) for i,j in spec["cost"]["matched_steps"]]:
        deltas=[]
        for seed in SEEDS:
            m=find("M1",seed,a)
            ref=find(model,seed,b)
            delta=ref["bpb"]-m["bpb"]
            deltas.append(delta)
            pairs.append(dict(seed=seed,control=model,step_M1=a,step_control=b,bpb_M1=m["bpb"],
                              bpb_control=ref["bpb"],delta=delta,flop_error_pct=100*(ref["flops"]/m["flops"]-1)))
        summaries.append(dict(control=model,step_M1=a,step_control=b,deltas=deltas,mean=mean(deltas),sd=stdev(deltas),
                              minimum=min(deltas),maximum=max(deltas),positive=sum(d>0 for d in deltas)))
    export("pairs.csv",pairs)
    write(MET/"comparisons.json",dict(paired=summaries,practical=summaries[0]["mean"]>=spec["metrics"]["threshold"]))
    for s in summaries:
        print(s)
    draw(avg)


if __name__=="__main__":
    run()
