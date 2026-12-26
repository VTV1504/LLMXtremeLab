"""Summarize the fixed validation probes separately from train batches."""

import json
from statistics import mean, median

from t1.protocol import SEEDS, validate
from t1.study import RUN, write
from .compare import export, style, plt, FIG, MET, read


def run():
    validate()
    states, gradients, training = [], [], []
    for seed in SEEDS:
        folder = RUN / f"seed{seed}"
        summary = read(folder/"summary.json")
        for p in summary["points"]:
            if "probe" not in p:
                continue
            step=p["step"]
            assert p["probe"]["labels"]==512
            for row in p["probe"]["rounds"]:
                assert row["finite"] and not row["nonfinite"]
                states.append(dict(seed=seed,step=step,**row))
            if "gradient" in p["probe"]:
                g=p["probe"]["gradient"]
                for i,b in enumerate(g["blocks"],1):
                    gradients.append(dict(seed=seed,step=step,block=i,alignment=b["alignment"],
                                          sum_norm=b["sum_norm"],zero=b["zero_norms"],error=g["max_error"],
                                          **{f"norm_{j}":v for j,v in enumerate(b["norms"],1)},
                                          **{"cos_"+k.replace(",",""):v for k,v in b["cosines"].items()}))
        rows=[json.loads(line) for line in (folder/"steps.jsonl").read_text().splitlines()]
        for start,stop in [(0,4000),(0,100),(3900,4000)]:
            segment=rows[start:stop]
            norms=[r["preclip"] for r in segment]
            training.append(dict(seed=seed,start=start+1,end=stop,median=median(norms),
                                 p95=sorted(norms)[int(.95*len(norms))-1],maximum=max(norms),
                                 clip_rate=mean(r["clipped"] for r in segment),
                                 mean_update=mean(r["update_l2"] for r in segment),
                                 mean_loss=mean(r["loss"] for r in segment),
                                 w1=mean(r["block_norms"][0] for r in segment),
                                 w2=mean(r["block_norms"][1] for r in segment)))
    assert len(states)==36 and len(gradients)==12
    export("states.csv",states)
    export("gradient.csv",gradients)
    export("training.csv",training)
    means=[]
    for step in [0,400,2000,4000]:
        for r in [1,2,3]:
            group=[s for s in states if s["step"]==step and s["round"]==r]
            assert [s["seed"] for s in group]==list(SEEDS)
            means.append(dict(step=step,round=r,**{k:mean(s[k] for s in group) for k in
                         ["input_norm","output_norm","update_norm","ratio","cosine","bpb"]}))
    export("states_mean.csv",means)
    style()
    fig,axes=plt.subplots(2,3,figsize=(15,8.7))
    fig.subplots_adjust(top=.81,bottom=.13,wspace=.29,hspace=.55,left=.07,right=.976)
    fig.suptitle("M1  /  Trạng thái qua ba vòng",x=.07,y=.965,ha="left",fontsize=20,fontweight="bold")
    fig.text(.07,.899,"512 nhãn validation cố định  ·  Trung bình ba seed  ·  Màu biểu thị bước huấn luyện",fontsize=12)
    for ax,(key,title) in zip(axes.flat,[("output_norm","Norm trạng thái ra"),("update_norm","Norm thay đổi"),
              ("ratio","Thay đổi tương đối"),("cosine","Cosine với trạng thái vào"),("bpb","BPB từ head dùng chung")]):
        for step,color,marker in zip([0,400,2000,4000],["#7a8194","#ad6811","#267f9e","#065c4f"],"o^Ds"):
            ax.plot([1,2,3],[s[key] for s in means if s["step"]==step],marker=marker,
                    label=str(step),color=color,lw=2)
        ax.set(title=title,xticks=[1,2,3],xlabel="Vòng")
        ax.grid(axis="y",alpha=.2)
    ax=axes[1,2]
    for block,color in [(1,"#23628c"),(2,"#ab4638")]:
        for j,seed in enumerate(SEEDS):
            pair=[g["alignment"] for g in gradients if g["seed"]==seed and g["block"]==block]
            ax.plot([0,1],pair,color=color,marker="o",lw=1.6,label=f"W{block}" if not j else None)
    ax.set(title="Alignment từng seed",xticks=[0,1],xticklabels=["0","4.000"],xlabel="Bước")
    ax.legend(frameon=False)
    ax.grid(axis="y",alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",ncol=4,bbox_to_anchor=(.97,.947),frameon=False)
    fig.text(.07,.032,"Mỗi chuyển tiếp so với đầu vòng tương ứng. Head chỉ được huấn luyện ở vòng 3. Ô cuối giữ từng seed thay vì lấy trung bình.",fontsize=11)
    fig.savefig(FIG/"dynamics.png",dpi=155)
    plt.close(fig)
    for seed in SEEDS:
        for step in (0,4000):
            rows=[s for s in states if s["seed"]==seed and s["step"]==step]
            print(seed,step,"update,cos,bpb",[[round(s[k],4) for k in ("update_norm","cosine","bpb")] for s in rows],
                  "alignment",[round(g["alignment"],4) for g in gradients if g["step"]==step and g["seed"]==seed])


if __name__=="__main__":
    run()
