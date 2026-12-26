"""Render the reviewed run tables and Vietnamese interpretation to a standalone PDF."""

import csv
import json
import statistics as st
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


SRC = Path("reports/phase1_5")
INK = "#132f45"
TEAL = "#007363"
LIGHT = "#e1f5ee"
GREY = "#486174"
LINE = "#d7e3e9"
BG = "#f1f6f8"
WHITE = "#ffffff"
W, H = 720, 1018
D = (2, 4, 6, 8)
SEEDS = (42, 43, 44)
for font, name in [("Regular","arial"), ("Bold","arialbd")]:
    pdfmetrics.registerFont(TTFont(font, f"C:/Windows/Fonts/{name}.ttf"))


def read(name):
    with (SRC/f"{name}.csv").open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def fmt(v, n=3, sign=False):
    return format(float(v), ("+" if sign else "")+f",.{n}f").translate(str.maketrans(".,",",."))


def mean(rows, field):
    return st.mean(float(r[field]) for r in rows)


def find(rows, **keys):
    return [r for r in rows if all(r[k]==str(v) for k,v in keys.items())]


def single(rows, **keys):
    row, = find(rows,**keys)
    return row


class Report:
    def __init__(self, output):
        self.c = canvas.Canvas(output, pagesize=(W,H), pageCompression=1)
        self.c.setTitle("GPT Baseline | Báo cáo Giai đoạn I.5")
        self.c.setAuthor("LLMXtremeLab")
        self.number=0

    def text(self,x,y,s,size=12,color=INK,bold=False,right=False,width=None):
        font="Bold" if bold else "Regular"
        self.c.setFont(font,size)
        self.c.setFillColor(HexColor(color))
        length=pdfmetrics.stringWidth(s,font,size)
        available = width if width else (x-38 if right else W-38-x)
        if length>available+.1 or y>987:
            raise ValueError(f"Page {self.number}, overflow by {length-available:.1f} pt: {s}")
        draw=self.c.drawRightString if right else self.c.drawString
        draw(x,H-y-size,s)

    def para(self,y,s,size=13,color=GREY,x=48,width=624):
        for line in simpleSplit(s,"Regular",size,width):
            self.text(x,y,line,size,color,width=width)
            y += size*1.39
        return y

    def rect(self,x,y,w,h,color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x,H-y-h,w,h,fill=1,stroke=0)

    def page(self,category,title,subtitle):
        if self.number:
            self.c.showPage()
        self.number+=1
        self.rect(48,39,14,13,TEAL)
        self.text(72,36,"LLMXTREME LAB    /    GIAI ĐOẠN I.5",11,TEAL,True)
        self.text(672,36,category,10,GREY,True,True)
        self.rect(48,68,624,.8,LINE)
        self.text(48,87,title,26,INK,True)
        self.para(133,subtitle,12)
        self.rect(48,950,624,.8,LINE)
        self.text(48,965,"GPT BASELINE    /    TINY SHAKESPEARE    /    VALIDATION    /    24.12.2026",9,GREY)
        self.text(672,964,f"{self.number:02d}   /   09",10,TEAL,True,True)

    def table(self,y,headers,widths,rows,h=30,highlight=(),size=11.8):
        assert sum(widths)==624
        for j,row in enumerate([headers,*rows]):
            header = j==0
            strong = j-1 in highlight
            self.rect(48,y,624,h,INK if header else LIGHT if strong else (BG if j%2==0 else WHITE))
            x=48
            for i,(s,w) in enumerate(zip(row,widths,strict=True)):
                fs=size-1 if header else size
                self.text(x+w-8 if i else x+8, y+(h-fs)/2-1,str(s),fs,
                          WHITE if header else TEAL if strong else INK,header or strong,i>0,w-16)
                x+=w
            y+=h
        self.rect(48,y,624,.7,LINE)
        return y

    def note(self,y,title,content,end=940):
        self.text(48,y,title,15,TEAL,True)
        if self.para(y+27,content,12.5)>end:
            raise ValueError(f"Page {self.number} note overlaps next section")

    def chart(self,name):
        self.c.drawImage(str(SRC/f"{name}.png"),42,H-704,636,526,preserveAspectRatio=True)


def render(path,notes):
    r=Report(str(path))
    means,points,jobs,paired = map(read,("means","curves","runs","paired"))
    b=find(jobs,group="B")
    summary=json.loads((SRC/"summary.json").read_text(encoding="utf-8"))
    r.page("01   /   TỔNG KẾT","Hiệu chỉnh GPT Baseline",
           "So sánh bốn độ sâu trên cùng chuỗi dữ liệu theo seed. Chỉ số chính là bits/byte trên toàn bộ validation tại bước 4.000. Giá trị thấp hơn tốt hơn.")
    r.rect(48,187,624,85,LIGHT)
    for x,title,value in [(65,"LƯỢT HUẤN LUYỆN",str(len(jobs))), (244,"BYTE-TOKEN",fmt(summary["costs"]["tokens"],0)),
                          (465,"CHECKPOINT ĐÃ CHẤM LẠI",str(summary["verified"]["checkpoints_rescored"]))]:
        r.text(x,204,title,10,TEAL,True)
        r.text(x,225,value,22,INK,True)
    r.text(48,302,"Kết quả sau 2.048.000 byte-token mỗi lượt",16,INK,True)
    rows=[]
    for d in D:
        a=single(means,depth=d,step=4000)
        rows.append([d,fmt(a["params"],0),fmt(a["bpb"],4),fmt(a["bpb_sd"],4),
                     fmt(a["perplexity"]),fmt(a["wall_s"],1)])
    r.table(340,["Block","Tham số","Bits/byte","SD mẫu","Perplexity","Train (s)"],
            [74,124,106,99,116,105],rows,h=36,highlight=[0,2])
    r.para(534,"Kết quả trung bình của ba seed 42, 43, 44. Hai dòng tô màu là mốc nhẹ 2 block và mốc lịch sử 6 block. Thời gian chỉ tính vòng train.",11)
    r.note(600,"Khi giữ cùng số token",notes["token"],710)
    r.note(720,"Khi giữ cùng chi phí ước tính",notes["compute"],830)
    r.note(839,"Quyết định nghiên cứu",notes["decision"])

    r.page("02   /   HỌC THEO NGÂN SÁCH","Độ sâu và ngân sách huấn luyện",
           "Nét mảnh biểu diễn từng seed. Nét đậm và thanh dọc là trung bình và ±1 SD mẫu. Các trục thời gian và FLOPs có thêm điểm validation trực tiếp. Bắt đầu hiển thị từ bước 100.")
    r.chart("learning")
    r.note(726,"Cách đọc các đường học",notes["curves"],833)
    r.note(840,"Điều kiện so sánh","Mỗi bước dùng 4 × 128 nhãn. Thời gian trên trục ngang của đường đậm là trung bình thời gian thực đo tại mốc. Đường nối chỉ dẫn mắt, không dùng loss nội suy để đối chiếu.")

    r.page("03   /   TRAIN VÀ VALIDATION","Cross-entropy và perplexity",
           "Loss train là trung bình 100 batch với dropout. Hai phép đo tiếp theo tắt dropout, dùng lần lượt 8.192 nhãn đầu tập train và 55.769 nhãn validation. Nét mảnh là từng seed, thanh dọc là ±1 SD mẫu.")
    r.chart("loss")
    r.note(726,"Dấu hiệu còn học được",notes["undertraining"],833)
    r.note(840,"Giới hạn","Perplexity được tính bằng exp(loss) trên từng lượt trước khi lấy trung bình. Dữ liệu chỉ gồm một corpus nhỏ. Loss trên mẫu train cố định không đại diện cho toàn bộ corpus hoặc chất lượng suy luận.")

    r.page("04   /   SO SÁNH THEO CẶP","Chênh lệch trên từng seed",
           "Mỗi dòng lấy bits/byte của độ sâu đang xét trừ đối chứng cùng seed. Giá trị âm có lợi cho mô hình đang xét. Các mốc trong một lượt có tương quan với nhau.")
    r.text(48,186,"Cùng 4.000 bước",16,INK,True)
    def diffrow(p):
        return [f'{p["depth"]} trừ {p["reference"]}']+[fmt(p[k],4,True) for k in
            ("delta_42","delta_43","delta_44","mean")]+[fmt(p["sample_sd"],4)]
    headers=["So sánh","Seed 42","Seed 43","Seed 44","Trung bình","SD mẫu"]
    widths=[100,106,106,106,111,95]
    rows=[diffrow(p) for p in find(paired,basis="tokens",anchor_step=4000)]
    r.table(218,headers,widths,rows,29)
    r.text(48,456,"Validation trực tiếp tại ba ngân sách FLOPs",16,INK,True)
    rows=[]
    for target in [400,1000,1300]:
        for d in D:
            a=single(means,match=target,depth=d)
            rows.append([target,d,a["step"],fmt(a["tokens"],0),fmt(float(a["flops"])/1e12,4),
                         fmt(a["error_pct"],4,True),fmt(a["bpb"],4),fmt(a["bpb_sd"],4)])
    r.table(490,["Mốc 6L","Block","Bước","Token","TFLOP","Lệch %","Bits/byte","SD"],
            [73,60,66,105,85,77,86,72],rows,26,[2,6,10],10.8)
    r.para(850,"Mốc 6L là số bước của GPT 6 block. Chọn bước nguyên gần nhất cho từng độ sâu. TFLOP bằng 10¹² phép toán theo quy ước matmul, chưa phải phép đo phần cứng. Bảng CSV lưu chênh lệch theo cặp cho cả ba ngân sách.",12)

    r.page("05   /   HIỆU QUẢ","Chất lượng theo chi phí",
           "Hai đồ thị trên dùng các mốc dương của B, lấy trung bình ba seed. Điểm đậm thuộc biên Pareto. Một điểm bị chi phối nếu có lựa chọn không tệ hơn ở cả hai trục và tốt hơn ở ít nhất một trục.")
    r.chart("frontiers")
    r.note(726,"Đánh đổi giữa thời gian và loss",notes["frontier"],833)
    r.note(840,"Sai số ngân sách","Biểu đồ 04 tách nhẹ các điểm theo chiều ngang để dễ đọc. Dùng số bước và sai lệch chi phí ở trang 4 cho đối chiếu. Từng mức token được xét riêng khi so hiệu quả theo số tham số.")

    r.page("06   /   CHẨN ĐOÁN","Gradient và cập nhật trạng thái ẩn",
           "Gradient từng block được đo trước khi clip. Các thống kê activation dùng cùng 512 token đầu của train ở chế độ eval. Tỷ lệ cập nhật là chuẩn của phần thay đổi chia cho chuẩn đầu vào, trục log.")
    r.chart("diagnostics")
    r.note(726,"Các block xử lý khác nhau ra sao?",notes["residual"],837)
    r.note(844,"Ổn định tối ưu",notes["gradient"])

    r.page("07   /   PILOT LEARNING RATE","Độ nhạy với learning rate",
           "Chỉ seed 42, cùng 1.000 bước. Hai ô LR 0,001 lấy từ lượt B sau khi xác minh giao thức. Bốn lượt còn lại được huấn luyện riêng. Không dùng pilot để chỉnh LR của B.")
    rows=[]
    for p in read("pilot"):
        rows.append([fmt(p["lr"],4),fmt(p["bpb2"],4),fmt(p["bpb6"],4),
                     fmt(p["change2"],4,True),fmt(p["change6"],4,True),
                     fmt(p["gap6_minus_2"],4,True),fmt(p["interaction"],4,True)])
    r.table(193,["LR","2 block","6 block","Đổi 2L","Đổi 6L","6L trừ 2L","Đổi hiệu"],
            [78,90,90,90,90,99,87],rows,37,[1])
    r.para(360,"Đơn vị bits/byte. Các cột thay đổi lấy LR 0,001 làm mốc trong cùng độ sâu. Cột cuối đo mức thay đổi của hiệu giữa hai độ sâu so với LR tham chiếu.",12)
    r.text(48,426,"Đường học của sáu ô pilot",16,INK,True)
    rows=[]
    for lr in (.0003,.001,.003):
        for d in (2,6):
            rows.append([fmt(lr,4),d]+[fmt(single(points,group="C",depth=d,step=k,lr=lr)["bpb"],4)
                                       for k in (100,200,300,400,1000)])
    r.table(466,["LR","Block","100","200","300","400","1.000"],[92,72,92,92,92,92,92],
            rows,31,[2,3])
    r.note(719,"Tín hiệu từ pilot",notes["pilot"],835)
    r.note(843,"Giới hạn của một seed","Các chênh lệch trên chỉ mô tả seed 42. Chưa đủ bằng chứng cho kiểm định tương tác LR và độ sâu. Cần phê duyệt riêng nếu muốn lặp lại ở seed mới.")

    r.page("08   /   CHI PHÍ VÀ BỘ NHỚ","Toàn bộ lượt chạy",
           "Mỗi dòng ứng với một lượt huấn luyện thực. B dùng LR 0,001 và 4.000 bước. C chỉ hiển thị bốn lượt bổ sung ở 1.000 bước. Tốc độ sinh greedy tính bằng byte mới mỗi giây.")
    rows=[]
    for j in jobs:
        p=single(points,group=j["group"],job=j["job"],step=4000 if j["group"]=="B" else 1000)
        rows.append([f'{j["group"]} {j["depth"]}L',j["seed"],fmt(j["lr"],4),fmt(p["bpb"],4),
                     fmt(j["wall_s"],1),fmt(j["cpu_s"],1),fmt(j["train_mib"],1),
                     fmt(j["inference_mib"],1),fmt(j["forward_ms"],2),fmt(j["generation_bytes_s"],1)])
    r.table(188,["Lượt","Seed","LR","BPB","Train s","CPU s","RAM T","RAM I","Fwd ms","Byte/s"],
            [55,45,61,66,66,70,64,64,66,67],rows,29,[12,13,14,15],10.4)
    r.para(698,"RAM T và RAM I là đỉnh working set của tiến trình train và suy luận (MiB), gồm runtime và lúc nạp trạng thái. Forward báo trung vị cho 128 byte. Sinh 32 byte mỗi lần, không KV cache. CPU cộng dồn các luồng nên có thể lớn hơn thời gian thực.",12)
    c=summary["costs"]
    r.note(809,"Chi phí thực thi",f'Vòng train dùng {fmt(c["wall_s"]/60,2)} phút và {fmt(c["cpu_s"]/60,2)} phút CPU cộng dồn. Toàn bộ phiên B và C gồm đánh giá và benchmark mất {fmt(summary["execution"]["elapsed_s"]/60,2)} phút thực. Tổng chi phí train theo quy ước là {fmt(c["flops"]/1e12,2)} TFLOP.')

    r.page("09   /   PHƯƠNG PHÁP VÀ QUYẾT ĐỊNH","Điều kiện tái lập và bước tiếp theo",
           "Bảo toàn GPT 6 block làm Historical Baseline và GPT 2 block làm Lightweight Baseline. Chưa triển khai kiến trúc Giai đoạn II.")
    sections=[
        ("01   Dữ liệu và kiến trúc","Tiny Shakespeare, byte thô, chia liên tiếp 90/5/5 trước khi lấy cửa sổ. Tập test giữ kín. Decoder-only Pre-LN, chiều 128, 4 head, MLP 512, GELU, dropout 0,1. Token embedding và head dùng chung trọng số. Mỗi block độc lập có 197.120 tham số."),
        ("02   Giao thức","CPU FP32, 4 luồng, AdamW, LR cố định, clip L2 ở 1,0. Bắt đầu lại từ bước 0. Tại bước 400, cả 12 lượt B khớp từng tensor của Giai đoạn I. Cùng seed cho cùng vị trí và chuỗi X, Y. Khởi tạo và mặt nạ dropout có thể khác khi thay độ sâu."),
        ("03   Kiểm chứng",notes["tests"]),
        ("04   Chi phí","FLOPs train ước tính bằng 6N[n(12d² + 2Td) + dV], với N là token, n là số block, d = T = 128 và V = 256. Bỏ qua softmax, chuẩn hóa, optimizer, validation và I/O. Thời gian đo có thể thay đổi theo tải máy."),
        ("05   Thiết kế trên giấy","Đã tách bốn đề xuất gồm Recursive Transformer, phản hồi theo độ sâu, hồi tiếp theo thời gian và mô hình kết hợp. Cần kiểm tra tính nhân quả, cách ly trạng thái, gradient của trọng số dùng chung và đối chứng khi tắt feedback."),
        ("06   Chờ người nghiên cứu đánh giá","Cần phê duyệt kiến trúc, khởi tạo, ngân sách, ablation và tập đánh giá độc lập trước Giai đoạn II. Chưa có kết quả về năng lực suy luận. Xem báo cáo kỹ thuật và CSV trong reports/phase1_5 để đối chiếu từng phép đo."),
    ]
    for i,(title,body) in enumerate(sections):
        r.note(184+126*i,title,body,304+126*i)
    r.c.save()


if __name__=="__main__":
    path=Path("output/pdf/phase1_5.pdf")
    path.parent.mkdir(parents=True,exist_ok=True)
    render(path,json.loads((SRC/"interpretation.json").read_text(encoding="utf-8")))
