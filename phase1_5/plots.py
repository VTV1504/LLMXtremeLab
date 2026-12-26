"""Create publication figures from verified Phase I.5 tables."""

import csv
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


OUT = Path("reports/phase1_5")
DEPTHS = [2, 4, 6, 8]
COLORS = {2:"#00846e",4:"#bd590e",6:"#2958ae",8:"#814ca0"}
MARKERS = {2:"o",4:"s",6:"D",8:"^"}
INK, MUTED = "#142f45", "#3e5968"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"xtick.color":MUTED,
                     "ytick.color":MUTED,"text.color":INK,"axes.labelcolor":INK,
                     "axes.titleweight":"bold","axes.titlecolor":INK})


def read(name):
    with (OUT/f"{name}.csv").open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(fig, title):
    with (OUT/f"{title}.png").open("xb") as out:
        fig.savefig(out,format="png",dpi=190,facecolor="white")
    plt.close(fig)


def grid():
    fig, axes = plt.subplots(2,2,figsize=(11.6,9.6))
    fig.subplots_adjust(left=.08,right=.974,bottom=.082,top=.875,hspace=.44,wspace=.21)
    return fig, axes.ravel()


def style(ax, title, x, y):
    ax.set_title(title,loc="left",fontsize=12,pad=12)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y",lw=.7,color="#dce5e9")
    ax.tick_params(length=0,pad=5)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}".replace(".",",")))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}".replace(".",",")))


def legend(fig):
    handles = [Line2D([],[],marker=MARKERS[d],lw=2,ms=6,label=f"{d} block",color=COLORS[d])
               for d in DEPTHS]
    fig.legend(handles=handles,ncol=4,frameon=False,loc="upper center",fontsize=12,
               bbox_to_anchor=(.51,.998))


def plot_series(ax, rows, x, y, scale, include_extra=False):
    for d in DEPTHS:
        sample=[r for r in rows if int(r["depth"])==d and (include_extra or r["main"]=="True")
                and r[y] and int(r["step"]) >= 100]
        for seed in (42,43,44):
            by_seed=sorted([r for r in sample if int(r["seed"])==seed], key=lambda r:int(r["step"]))
            ax.plot([float(r[x])/scale for r in by_seed],[float(r[y]) for r in by_seed],
                    color=COLORS[d],lw=.8,alpha=.28)
        ordered = [[r for r in sample if int(r["step"])==step]
                   for step in sorted({int(r["step"]) for r in sample})]
        xx = [st.mean(float(r[x]) for r in rs)/scale for rs in ordered]
        yy = [st.mean(float(r[y]) for r in rs) for rs in ordered]
        sd = [st.stdev(float(r[y]) for r in rs) for rs in ordered]
        ax.errorbar(xx,yy,yerr=sd,color=COLORS[d],marker=MARKERS[d],markersize=4.5,
                    capsize=2,elinewidth=1,lw=1.8)


def learning(rows):
    fig, axes = grid()
    legend(fig)
    for ax, (x, unit, scale, title) in zip(axes,[
        ("step","Bước cập nhật",1,"01   Theo số bước"),
        ("tokens","Triệu byte-token",1e6,"02   Theo lượng dữ liệu"),
        ("wall_s","Giây huấn luyện",1,"03   Theo thời gian thực"),
        ("flops","TFLOP huấn luyện ước tính",1e12,"04   Theo chi phí tính toán"),
    ]):
        style(ax,title,unit,"Bits/byte")
        plot_series(ax,rows,x,"bpb",scale,include_extra=x in ("flops","wall_s"))
    save(fig,"learning")
    fig,axes = grid()
    legend(fig)
    for ax,(y,unit,title) in zip(axes,[
        ("train100","Nat/byte","01   Train, trung bình 100 bước"),
        ("probe_ce","Nat/byte","02   Mẫu train cố định"),
        ("val_ce","Nat/byte","03   Validation"),
        ("perplexity","Perplexity theo byte","04   Validation"),
    ]):
        style(ax,title,"Bước cập nhật",unit)
        plot_series(ax,rows,"step",y,1)
    save(fig,"loss")


def tradeoffs(means):
    fig,axes=grid()
    legend(fig)
    for ax,(cost,label,scale,title) in zip(axes[:2],[
        ("flops","TFLOP huấn luyện ước tính",1e12,"01   Biên Pareto theo FLOPs"),
        ("wall_s","Giây huấn luyện",1,"02   Biên Pareto theo thời gian"),
    ]):
        style(ax,title,label,"Bits/byte")
        p = [r for r in read("pareto") if r["seed"]=="mean" and r["cost_metric"]==cost]
        for r in p:
            d=int(r["depth"])
            ax.scatter(float(r["cost"])/scale,float(r["bpb"]),s=35,color=COLORS[d],
                       marker=MARKERS[d],alpha=1 if r["efficient"]=="True" else .3,zorder=3)
        efficient=sorted((r for r in p if r["efficient"]=="True"),key=lambda r:float(r["cost"]))
        ax.plot([float(r["cost"])/scale for r in efficient],[float(r["bpb"]) for r in efficient],
                lw=1,ls="--",color=INK)
    ax=axes[2]
    style(ax,"03   Số tham số và chất lượng","Triệu tham số","Bits/byte")
    for step,linestyle in zip((400,1000,2000,4000),(":","--","-.","-")):
        pts=[r for r in means if int(r["step"])==step]
        ax.plot([float(r["params"])/1e6 for r in pts],[float(r["bpb"]) for r in pts],
                color=MUTED,ls=linestyle,label=f"{step} bước")
        for r in pts:
            d=int(r["depth"])
            ax.scatter(float(r["params"])/1e6,float(r["bpb"]),marker=MARKERS[d],color=COLORS[d],zorder=3)
    ax.legend(fontsize=8,loc="best",framealpha=.95,ncols=2)
    ax=axes[3]
    style(ax,"04   So sánh trực tiếp theo FLOPs","Ngân sách theo bước GPT 6 block","Bits/byte")
    for d in DEPTHS:
        pts=[r for r in means if int(r["depth"])==d and r["match"]]
        ax.errorbar([int(r["match"])+(d-5)*9 for r in pts],[float(r["bpb"]) for r in pts],
                    yerr=[float(r["bpb_sd"]) for r in pts],color=COLORS[d],
                    fmt=MARKERS[d],ms=6,capsize=3)
    ax.set_xticks([400,1000,1300])
    save(fig,"frontiers")


def diagnostics(rows):
    fig,axes=grid()
    legend(fig)
    for ax,(y,label,title) in zip(axes,[
        ("mean_preclip_grad","L2 trước clip","01   Gradient trung bình, bước 2.001–4.000"),
        ("output_l2","L2 đầu ra","02   Activation tại bước 4.000"),
        ("residual_ratio","Tỷ lệ theo chuẩn Frobenius","03   Cập nhật residual tại bước 4.000"),
        ("cosine","Cosine trung bình","04   Độ tương đồng đầu vào và đầu ra"),
    ]):
        style(ax,title,"Vị trí block",label)
        for d in DEPTHS:
            values=[[float(r[y]) for r in rows if int(r["depth"])==d and int(r["step"])==4000
                     and int(r["layer"])==i] for i in range(1,d+1)]
            ax.errorbar(range(1,d+1),[st.mean(v) for v in values],yerr=[st.stdev(v) for v in values],
                        color=COLORS[d],marker=MARKERS[d],ms=5,capsize=2)
        ax.set_xticks(range(1,9))
        if y=="residual_ratio":
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}".replace(".",",")))
    save(fig,"diagnostics")


if __name__=="__main__":
    learning([r for r in read("curves") if r["group"]=="B"])
    tradeoffs(read("means"))
    diagnostics([r for r in read("layers") if r["group"]=="B"])
