"""Render the Phase I research report from verified run statistics."""

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

INK, MUTED, RULE = "#102b40", "#435d71", "#dce6eb"
TEAL, LIGHT = "#00766b", "#e4f5ef"
COLORS = {2: TEAL, 4: "#c05519", 6: "#2856ae", 8: "#835394"}
DEPTHS = list(COLORS)
WIDTH, HEIGHT = 720, 1018
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 11})


def fmt(value, places=2, signed=False):
    spec = ("+" if signed else "") + f",.{places}f"
    return format(value, spec).translate(str.maketrans(".,", ",."))


def label(fig, x, y, text, size=12, color=INK, weight="normal", align="left"):
    fig.text(x / WIDTH, 1 - y / HEIGHT, text, ha=align, va="top", color=color,
             fontsize=size, fontweight=weight, linespacing=1.5)


def rule(fig, y):
    fig.add_artist(Line2D([48 / WIDTH, 672 / WIDTH], [1-y/HEIGHT]*2, lw=0.8, color=RULE))


def box(fig, x, y, w, h, fill):
    fig.add_artist(Rectangle((x / WIDTH, 1 - (y+h)/HEIGHT), w / WIDTH, h / HEIGHT,
                             transform=fig.transFigure, color=fill, lw=0, zorder=-1))


def page(number, title, subtitle):
    fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72), facecolor="white")
    box(fig, 48, 39, 16, 12, TEAL)
    label(fig, 73, 38, "LLM XTREME LAB     /     GIAI ĐOẠN I", 10, TEAL, "bold")
    label(fig, 672, 38, "NGHIÊN CỨU KIẾN TRÚC GPT     •     23.12.2026", 9, MUTED, align="right")
    rule(fig, 68)
    label(fig, 48, 92, title, 25, INK, "bold")
    label(fig, 48, 139, subtitle, 12, MUTED)
    rule(fig, 954)
    label(fig, 48, 969, "GPT BASELINE     /     TINY SHAKESPEARE     /     CPU • FP32", 9, MUTED)
    label(fig, 672, 968, f"{number:02d}    /    04", 10, TEAL, "bold", "right")
    return fig


def cost(summary):
    fig = page(3, "Chi phí và hiệu năng CPU",
               "Cùng số token huấn luyện, các độ sâu có số tham số và thời gian xử lý khác nhau.")
    depths = summary["depths"]
    label(fig, 48, 184, "Thời gian huấn luyện mỗi lượt, giây", 16, INK, "bold")
    ax = axis(fig, 229, 409, 0)
    times = [depths[str(d)]["train_wall_s"]["mean"] for d in DEPTHS]
    ax.bar(DEPTHS, times, width=1.15, color=list(COLORS.values()))
    ax.set_xticks(DEPTHS, [f"{d} block" for d in DEPTHS])
    ax.set_ylim(0, max(times) * 1.2)
    for d, value in zip(DEPTHS, times, strict=True):
        ax.annotate(fmt(value, 2), (d, value), xytext=(0, 5), textcoords="offset points",
                    color=INK, fontsize=11, weight="bold", ha="center")
    rows = []
    for d in DEPTHS:
        r = depths[str(d)]
        rows.append([str(d), fmt(r["train_cpu_s"]["mean"]), fmt(r["train_tokens_s"]["mean"], 0),
                     fmt(r["forward_median_ms"]["mean"]), fmt(r["greedy_tokens_s"]["mean"], 1),
                     fmt(r["peak_working_set_mib"]["mean"], 1)])
    table(fig, 460, [60, 191, 312, 430, 550, 658],
          ["Block", "CPU (s)", "Train (tok/s)", "Forward (ms)", "Sinh (byte/s)", "RAM (MiB)"], rows, 2)
    label(fig, 48, 649,
          "Mỗi cột là trung bình ba phiên. CPU cộng dồn thời gian của các luồng. Biểu đồ đo thời gian\n"
          "thực của vòng huấn luyện, loại trừ đánh giá. RAM là đỉnh của toàn tiến trình suy luận.\n"
          "Forward đo trung vị cho một mẫu 128 byte. Sinh greedy 32 byte, không dùng KV cache.", 11, MUTED)
    label(fig, 48, 732, "Ngân sách toàn bộ 12 lượt", 15, INK, "bold")
    box(fig, 48, 772, 624, 79, LIGHT)
    for x, title, value in [
        (64, "TOKEN HUẤN LUYỆN", fmt(summary["total_training_tokens"], 0)),
        (278, "VÒNG HUẤN LUYỆN", fmt(summary["total_train_wall_s"], 1) + " s"),
        (478, "CPU CỘNG DỒN", fmt(summary["total_train_cpu_s"], 1) + " s"),
    ]:
        label(fig, x, 787, title, 9, TEAL, "bold")
        label(fig, x, 808, value, 17, INK, "bold")
    label(fig, 48, 873, "Máy đo dùng Intel Core i5-1135G7 với 4 luồng PyTorch. Mỗi checkpoint có một phiên\n"
          "benchmark riêng. Tải máy và nhiệt độ có thể ảnh hưởng đến tốc độ ghi nhận.", 11, MUTED)
    return fig


def protocol(summary):
    fig = page(4, "Đối chiếu theo seed và khả năng tái lập",
               "Đối chiếu từng cặp trên cùng chuỗi nhãn để kiểm soát khác biệt do lấy mẫu train.")
    label(fig, 48, 186, "Chênh lệch bits/byte so với GPT 6 block", 15, INK, "bold")
    rows = []
    for d in (2, 4, 8):
        delta = summary["depths"][str(d)]["delta_bpb_vs_6"]
        rows.append([f"{d} − 6"] + [fmt(x, 4, True) for x in delta["paired"]]
                    + [fmt(delta["mean"], 4, True), fmt(delta["sample_sd"], 4)])
    table(fig, 223, [60, 223, 333, 440, 557, 658],
          ["Block", "Seed 42", "Seed 43", "Seed 44", "Trung bình", "SD"], rows)
    label(fig, 48, 378, "SD là độ lệch chuẩn mẫu của ba chênh lệch. Ba seed cho phép mô tả biến thiên\n"
          "trong thí nghiệm này. Chưa đủ dữ liệu để kết luận về ý nghĩa thống kê.", 11, MUTED)
    sections = [
        (455, "01    Mô hình và quy trình tối ưu",
         "Transformer decoder-only, Pre-LN, 4 head, chiều 128, MLP 512, GELU, dropout 0,1.\n"
         "Mỗi block có trọng số riêng. Lớp dự đoán dùng chung ma trận với token embedding.\n"
         "AdamW, LR 0,001, batch 4 × 128, lấy mẫu có hoàn lại. Dùng checkpoint bước 400."),
        (575, "02    Dữ liệu và đánh giá",
         "Tiny Shakespeare, token theo byte. Chia liên tiếp 90/5/5 trước khi tạo cửa sổ.\n"
         "Validation gồm 55.769 nhãn, mỗi nhãn được chấm một lần. Giữ riêng tập test.\n"
         "Bits/byte bằng loss chia ln(2). Perplexity trên từng seed bằng exp(loss)."),
        (695, "03    Kiểm chứng",
         "Đã chạy lại ba seed của GPT 6 block. Cả 52 tensor của mỗi lượt khớp bản gốc.\n"
         "Đã chấm lại checkpoint cuối của 12 lượt, kiểm tra chuỗi nhãn và số đo thời gian.\n"
         "Cả 20 kiểm thử đạt. Không có cửa sổ validation nào trùng nguyên văn trong train."),
        (815, "04    Giới hạn và hướng nghiên cứu",
         "Đây là mốc dự đoán byte trên một corpus nhỏ. Kết quả chưa phản ánh khả năng\n"
         "suy luận hoặc chất lượng khi tăng ngân sách. Các thí nghiệm tiếp theo cần đối chiếu\n"
         "cả số tham số, token và chi phí tính toán trên cùng seed."),
    ]
    for y, title, text in sections:
        label(fig, 48, y, title, 14, TEAL, "bold")
        label(fig, 48, y+30, text, 11.5, INK)
    return fig


def table(fig, y, xs, headers, rows, highlight=-1, height=34):
    box(fig, 48, y, 624, 31, INK)
    for i, (x, title) in enumerate(zip(xs, headers, strict=True)):
        label(fig, x, y+9, title, 10, "white", "bold", "right" if i else "left")
    for j, row in enumerate(rows):
        top = y+31+j*height
        if j == highlight:
            box(fig, 48, top, 624, height, LIGHT)
        for i, (x, value) in enumerate(zip(xs, row, strict=True)):
            label(fig, x, top+9, value, 11, TEAL if j == highlight else INK,
                  "bold" if j == highlight else "normal", "right" if i else "left")
        rule(fig, top+height)


def axis(fig, top, bottom, places):
    ax = fig.add_axes([101/WIDTH, 1-bottom/HEIGHT, 548/WIDTH, (bottom-top)/HEIGHT])
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", colors=MUTED, labelsize=10, length=0, pad=9)
    ax.grid(axis="y", color=RULE, lw=0.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v, places)))
    return ax


def overview(summary):
    by_depth = summary["depths"]
    ref = by_depth["6"]
    fig = page(1, "GPT Baseline  /  Báo cáo cuối Giai đoạn I",
               "Ảnh hưởng của độ sâu đến dự đoán byte kế tiếp khi giữ cố định số token huấn luyện.")
    box(fig, 48, 181, 624, 89, LIGHT)
    for x, name, value in [
        (64, "MỐC 6 BLOCK  ·  BITS/BYTE", fmt(ref["bits_per_byte"]["mean"], 4)),
        (285, "PERPLEXITY THEO BYTE", fmt(ref["perplexity"]["mean"], 3)),
        (501, "SỐ THAM SỐ", fmt(ref["parameters"], 0)),
    ]:
        label(fig, x, 199, name, 9, TEAL, "bold")
        label(fig, x, 221, value, 22, INK, "bold")
    label(fig, 48, 301, "Validation sau 400 bước", 16, INK, "bold")
    label(fig, 48, 331, "Bits/byte, càng thấp càng tốt. Thanh dọc biểu diễn ± 1 độ lệch chuẩn mẫu.", 11, MUTED)
    ax = axis(fig, 367, 548, 3)
    for depth in DEPTHS:
        bpb = by_depth[str(depth)]["bits_per_byte"]
        ax.errorbar(depth, bpb["mean"], yerr=bpb["sample_sd"], fmt="o", ms=10, capsize=7,
                    color=COLORS[depth], elinewidth=2, capthick=2)
    ax.set_xticks(DEPTHS, [f"{d} block" for d in DEPTHS])
    ax.set_xlim(1, 9)
    ax.margins(y=0.16)
    rows = []
    for d in DEPTHS:
        r = by_depth[str(d)]
        rows.append([str(d), fmt(r["parameters"], 0), fmt(r["bits_per_byte"]["mean"], 4),
                     fmt(r["bits_per_byte"]["sample_sd"], 4), fmt(r["perplexity"]["mean"], 3),
                     fmt(r["delta_bpb_vs_6"]["mean"], 4, True) if d != 6 else "Mốc"])
    table(fig, 600, [60, 214, 324, 407, 523, 658],
          ["Block", "Tham số", "Bits/byte", "SD", "Perplexity", "Δ so với 6"], rows, 2)
    winner = min(DEPTHS, key=lambda d: by_depth[str(d)]["bits_per_byte"]["mean"])
    label(fig, 48, 801, f"GPT {winner} block có bits/byte trung bình thấp nhất trong bốn cấu hình.", 13, TEAL, "bold")
    label(fig, 48, 838,
          "Mỗi độ sâu dùng ba seed và 204.800 token mỗi seed. Cột Δ là chênh lệch bits/byte\n"
          "so với GPT 6 block trên cùng seed, lấy trung bình ba cặp. Giá trị âm là cải thiện.\n"
          "Giữ nguyên GPT 6 block làm mốc lịch sử để bảo toàn khả năng đối chiếu.", 12, MUTED)
    return fig


def learning(points):
    def mean(depth, step, key):
        return statistics.mean(float(p[key]) for p in points
                               if int(p["depth"]) == depth and int(p["step"]) == step)
    fig = page(2, "Đường học qua năm mốc đo",
               "Các bảng dùng trung bình của ba seed. Biểu đồ phóng to đoạn từ bước 100 đến 400.")
    label(fig, 48, 184, "Bits/byte trên validation", 16, INK, "bold")
    ax = axis(fig, 250, 457, 2)
    steps = [0, 100, 200, 300, 400]
    for d, marker in zip(DEPTHS, ["o", "s", "D", "^"], strict=True):
        ax.plot(steps[1:], [mean(d, step, "bits_per_byte") for step in steps[1:]],
                color=COLORS[d], lw=2, marker=marker, ms=6, label=f"{d} block")
    ax.set_xticks(steps[1:], [f"Bước {s}" for s in steps[1:]])
    ax.legend(loc="lower right", bbox_to_anchor=(1.02, 1.015), ncols=4,
              frameon=False, fontsize=10)
    ax.margins(y=0.12)
    rows = [[str(d)] + [fmt(mean(d, step, "bits_per_byte"), 4) for step in steps] for d in DEPTHS]
    xs = [60, 242, 342, 446, 552, 658]
    table(fig, 503, xs, ["Block"] + [f"Bước {s}" for s in steps], rows, 2, 30)
    label(fig, 48, 688, "GPT 6 block  /  Cross-entropy và perplexity", 15, INK, "bold")
    rows = []
    for step in steps:
        interval = fmt(mean(6, step, "train_interval_loss"), 4) if step else "—"
        rows.append([str(step), fmt(step * 512, 0), interval, fmt(mean(6, step, "train_probe_loss"), 4),
                     fmt(mean(6, step, "validation_loss"), 4), fmt(mean(6, step, "perplexity"), 3)])
    table(fig, 725, [60, 195, 311, 422, 532, 658],
          ["Bước", "Token", "Train 100", "Train cố định", "Validation", "Perplexity"], rows, 4, 28)
    label(fig, 48, 908, "Loss tính theo nat/byte. Train 100 lấy trung bình 100 batch vừa qua có dropout.\n"
          "Train cố định dùng 8.192 nhãn đầu tập train và tắt dropout như khi chấm validation.", 10, MUTED)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New PDF file")
    parser.add_argument("--preview", type=Path, help="New folder for PNG proofs")
    args = parser.parse_args()
    root = Path("runs/phase1-scaling")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    with (root / "curves.csv").open(encoding="utf-8") as stream:
        points = list(csv.DictReader(stream))
    if len(points) != 60 or len(summary["runs"]) != 12:
        raise ValueError("Missing experiments")
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=False)
    pages = [overview(summary), learning(points), cost(summary), protocol(summary)]
    for number, fig in enumerate(pages, start=1):
        fig.canvas.draw()
        for text in fig.texts:
            bounds = text.get_window_extent().transformed(fig.transFigure.inverted())
            if bounds.x1 > 0.95 or bounds.x0 < 0.05:
                raise ValueError(f"Page {number} overflow: {text.get_text()}")
        if args.preview:
            fig.savefig(args.preview / f"page-{number}.png", dpi=76)
    with args.output.open("xb") as stream, PdfPages(stream, metadata={
        "Title": "GPT Baseline | Báo cáo cuối Giai đoạn I", "Author": "LLMXtremeLab"
    }) as pdf:
        for fig in pages:
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Saved {len(pages)} pages to {args.output}")


if __name__ == "__main__":
    main()
