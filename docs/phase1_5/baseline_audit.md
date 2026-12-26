# Giai đoạn I.5 · Kiểm toán độc lập GPT Baseline

Ngày 23/12/2026 · [Yêu cầu, mục 10](../../prompts/phase_1/1-final.md) · [20 kiểm thử](test_inventory.md) · [Manifest](experiment_manifest.json)

**Hoàn tất A. B–F chỉ là kế hoạch chờ duyệt.** Đủ bằng chứng dùng GPT 6 block làm **Historical Baseline** và GPT 2 block làm **Lightweight Baseline** theo giao thức 400 bước. Chưa có bằng chứng về thứ hạng ở 1.000–4.000 bước. Không khởi động lượt nghiên cứu, benchmark tốc độ mới hay kiến trúc mới.

## 1. Mục tiêu và hiện trạng

Kiểm tra độc lập tính đúng của mốc tham chiếu và xác định điều kiện cần trước khi tăng ngân sách. Đã rà soát mã GPT, hai vòng train, ba cấu hình, các trình kiểm tra, báo cáo và dữ liệu lưu cục bộ. Thư mục chưa có Git. Có 12 checkpoint ma trận độ sâu, ba checkpoint tham chiếu 6 block và một replay cùng seed 42. Bốn tệp 6 block cũ không phải bốn seed bổ sung.

**Phương án.** Đọc mã, chạy lại các kiểm thử và lệnh xác minh hiện có, sau đó kiểm tra trực tiếp tensor và từng cửa sổ với nguồn byte thô. Không sửa mã, tải corpus hay thay đổi tiêu chí. Không chọn hay đánh giá trên test cuối. Chỉ đọc toàn tệp để xác thực nguồn, các phép đối chiếu sử dụng train và validation.

## 2. Kiến trúc và số tham số

[model.py, dòng 11–94](../../gpt_baseline/model.py) định nghĩa GPT decoder-only. Mỗi block có Pre-LN trước attention và MLP, kết nối residual, GELU, dropout 0,1. Bốn head, mỗi head 32 chiều. Context 128. QKV gộp, linear không bias. Độ sâu n chỉ số lượng block độc lập, không phải tên dòng mô hình thương mại.

| Thành phần | Công thức | Tham số |
|---|---|---:|
| Token embedding và đầu dự đoán dùng chung | 256 × 128 | 32.768 |
| Vị trí học được | 128 × 128 | 16.384 |
| LayerNorm cuối | 2 × 128 | 256 |
| **Phần cố định** | | **49.408** |
| Mỗi block, QKV và projection | 4 × 128² | 65.536 |
| Mỗi block, hai ma trận MLP | 2 × 128 × 512 | 131.072 |
| Mỗi block, hai LayerNorm | 2 × 2 × 128 | 512 |
| **Mỗi block độc lập** | | **197.120** |

**P(n) = 49.408 + 197.120 × n.** Đếm trực tiếp bằng tổng `numel()` của tham số mô hình nạp strict và đếm riêng từng tensor trong state dict. Toàn bộ tham số hữu hạn, có gradient được bật và không có hai tham số đăng ký với cùng địa chỉ đầu. Kết quả khớp trên cả ba seed mỗi độ sâu.

| Số block | Dự kiến | Thực đếm mỗi seed | Tensor | Vai trò |
|---:|---:|---:|---:|---|
| 2 | 443.648 | 443.648 | 20 | Lightweight Baseline |
| 4 | 837.888 | 837.888 | 36 | Đối chứng độ sâu |
| 6 | 1.232.128 | 1.232.128 | 52 | Historical Baseline |
| 8 | 1.626.368 | 1.626.368 | 68 | Đối chứng độ sâu |

Đầu ra gọi trực tiếp `F.linear(..., self.token.weight)` ở dòng 94, nên chỉ tính ma trận này một lần. `nn.Sequential` tạo từng `Block(config)` riêng. Kiểm thử 3 trong danh mục còn kiểm tra gradient đầu ra truyền về embedding.

## 3. Giao thức thực thi và bằng chứng

| Nội dung | Kết quả xác minh | Vị trí |
|---|---|---|
| Tokenizer | ID bằng giá trị byte 0–255. Không học từ vựng, không đổi xuống dòng hay thêm token đặc biệt. 128 token là 128 byte, có thể khác 128 ký tự. | [data.py 10–46](../../gpt_baseline/data.py) |
| Dữ liệu | SHA-256 khớp manifest. Tách trước khi lấy mẫu. Khoảng nửa mở train [0, 1.003.854), validation [1.003.854, 1.059.624), test giữ lại [1.059.624, 1.115.394). | data.py 34–46 |
| Cửa sổ | Lấy mẫu đều có hoàn lại, 4 cửa sổ mỗi bước, 129 byte mỗi cửa sổ. X là 128 byte đầu, Y là 128 byte cuối. Không cắt xuyên split. | data.py 49–55 |
| Nhân quả và độc lập mẫu | SDPA với `is_causal=True`, trục batch tách biệt, LayerNorm trên chiều đặc trưng. Không lưu hidden state qua lần gọi. Prefix và tính độc lập mẫu qua kiểm thử 1–2. | model.py 38–47, 64–66, 88–94 |
| Khởi tạo | Embedding và linear theo phân phối chuẩn σ = 0,02. Tái khởi tạo hai projection đầu ra residual mỗi block với σ = 0,02 / √(2n). LayerNorm mặc định. | model.py 70–86 |
| Tối ưu | AdamW β = (0,9, 0,95), decay 0,1 với tensor từ hai chiều, 0 với vector. LR 0,001 cố định, không warmup, không scheduler. | [experiment.py 92–116](../../gpt_baseline/experiment.py), [run_scaling.py 64–91](../../run_scaling.py) |
| Vòng train | Xóa gradient mỗi bước. Cross-entropy trên 512 nhãn, backward, clip chuẩn L2 toàn bộ tham số ở 1,0 với lỗi khi không hữu hạn, rồi optimizer step. Không tích lũy gradient. | experiment.py 108–118, run_scaling.py 82–93 |
| Seed | Khởi tạo PyTorch deterministic, bốn luồng CPU. Generator CPU riêng cho sampler. Model và dropout dùng RNG toàn cục. Đổi độ sâu làm thay đổi tiêu thụ RNG của mô hình. | experiment.py 43–46, 103 và run_scaling.py 65–71 |
| Validation | Eval, tắt dropout, khôi phục mode. Cộng NLL theo nhãn rồi chia 55.769. 435 cửa sổ đủ + phần dư 89 nhãn. Vị trí bắt đầu lại từ 0 mỗi cửa sổ. Đã so khớp chính xác chuỗi X, Y với lát cắt validation. | data.py 58–67, experiment.py 74–89 |
| Chỉ số | Bits/byte = loss / ln(2), perplexity = exp(loss). Tính từng seed trước khi lấy trung bình và SD mẫu. Chọn bước 400 cố định. Mẫu train 8.192 nhãn đầu tắt dropout khác loss trung bình batch đang train. | run_scaling.py 72–99, [analyze_scaling.py 32–47, 105–131](../../analyze_scaling.py) |
| Checkpoint | Định dạng gpt-phase1-v1, load CPU, weights_only, kiểm tra protocol và hash corpus khai báo, strict state dict. Đối chiếu checksum tệp và metadata bằng trình kiểm tra riêng. | experiment.py 141–165, run_scaling.py 134–139, analyze_scaling.py 50–82 |

## 4. Cùng seed có thật sự lấy cùng dữ liệu?

**Có, trong ma trận 12 lượt Giai đoạn I được kiểm tra.** Với từng seed, tái tạo độc lập 400 lần gọi lấy 4 vị trí, so X và Y do sampler trả về với lát cắt trực tiếp từ train. Cả 4.800 cửa sổ của ba chuỗi đều khớp. Băm Y theo đúng thứ tự batch, int64 little-endian như ở [run_scaling.py dòng 85](../../run_scaling.py). Mỗi hash tái tạo khớp với bốn bản lưu của seed đó trong metadata. Ba seed cho ba chuỗi khác nhau.

| Seed | SHA-256 của Y đã tái tạo và lưu trong 4 checkpoint | Số khớp |
|---:|---|---:|
| 42 | `17fcf1249155a03fb4640c2e8e890ea4d4b8654b7c37d9bf8589350b810cb0c3` | 4/4 |
| 43 | `6c4afb4600f5997e52904c664bc5729ed8021429a1e58778478fb7ab7a7b4ba5` | 4/4 |
| 44 | `0c59ff2c85104353874fa2e620360d3039ef214cb22020673a38f4d21a681229` | 4/4 |

Mỗi chuỗi Y dài 128 byte đã lấy chỉ xuất hiện ở một vị trí trong train, nên với cách dịch nhãn đã xác minh có thể truy ngược X. Điều này không loại trừ việc sampler bốc lại cùng vị trí. Bản cũ chỉ băm Y. Hash X và vị trí trong manifest được tái tạo khi audit, không phải log đầu vào từ lúc train. Không suy rộng kết quả này cho các bước sau 400, trọng số khởi tạo hay mặt nạ dropout.

## 5. Kiểm thử, tái lập và diễn giải

- [20/20 kiểm thử đạt](test_inventory.md). Replay 42 có cùng validation và khớp toàn bộ 52 tensor. Ba checkpoint 6 block trong lưới cũng khớp trọng số bản tham chiếu tương ứng. Chỉ số cuối của 12 checkpoint khớp khi nạp và chấm lại. Đối chiếu 60 điểm đã lưu, thời gian và CSV/JSON thành công. Không có trọng số ở các bước giữa để chấm lại độc lập từng điểm.
- Đối chiếu dữ liệu train–validation theo công cụ cũ cho 0/436 cửa sổ validation nguyên vẹn xuất hiện trong train. Vẫn có thể trùng đoạn ngắn. Tập test không tham gia.
- Từ [curves.csv đã có](../../runs/phase1-scaling/curves.csv), chênh lệch trung bình 6 trừ 2 block lần lượt là 0,0572 / 0,0369 / 0,0287 / 0,0186 bits/byte ở bước 100 / 200 / 300 / 400. Khoảng cách 8 trừ 2 tăng nhẹ từ 0,0505 lên 0,0522 ở bước 200–300, sau đó về 0,0222. Xu hướng thu hẹp không đơn điệu cho mọi cặp. Ba seed và một LR không đủ kết luận hội tụ hay ưu thế tổng quát.

## 6. Phát hiện, mức độ và rủi ro

Chưa phát hiện lỗi làm sai số tham số, cách dịch nhãn, mask hay điểm validation cuối trong phạm vi đã kiểm. Các giới hạn dưới đây có bằng chứng trực tiếp trong mã. Hậu quả dự báo cho nghiên cứu mới chưa xảy ra trong các lượt đã kiểm.

| Mức độ và vị trí | Bằng chứng và ảnh hưởng | Cách xử lý và kiểm thử đề xuất, chưa triển khai |
|---|---|---|
| Cao nếu định tiếp tục từ checkpoint cũ · experiment.py 141–165, run_scaling.py 137–139 | Tệp chỉ có state_dict và metadata, thiếu hai moment AdamW, bộ đếm tối ưu, RNG dropout và generator lấy mẫu. Nạp lại rồi bắt đầu optimizer mới sẽ đổi quỹ đạo ngay cả với LR cố định. | Chạy mới từ 0. Định dạng riêng lưu đủ trạng thái. So sánh chạy liền với dừng và nạp lại tại mốc. |
| Trung bình · [__main__.py 37–43](../../gpt_baseline/__main__.py), experiment.py 155–165 | Lệnh evaluate chỉ in cặp điểm cũ/mới. Hàm load tự nó không xác minh checksum tệp ngoài. Mã thoát thành công không chứng minh hai điểm bằng nhau. Không thấy sai lệch thực ở checkpoint đã kiểm. | Dùng trình verify hiện có. Sau duyệt bổ sung test cố tình lệch checksum/metrics và yêu cầu mã thoát lỗi ở trình kiểm chứng mới. |
| Trung bình · run_scaling.py 78–112, analyze_scaling.py 32–47, 69–76 | Chỉ thời gian tổng, chỉ trọng số cuối. Các mốc giữa chỉ kiểm tra nhất quán số học. Không thể khôi phục wall time từng mốc hay chấm lại 100–300 từ tệp cũ. | Ghi đồng hồ tích lũy và checkpoint đầy đủ mỗi mốc, kiểm tra tính đơn điệu và chấm lại. |
| Trung bình · [benchmark.py 33–48](../../gpt_baseline/benchmark.py), analyze_scaling.py 92 | Trên Windows có peak working set tiến trình suy luận. Chưa đo peak train. Khi hệ điều hành không có peak_wset, benchmark có thể trả null và phép chia cho 2²⁰ không xử lý null. Rủi ro chuyển nền tảng, chưa tái hiện lỗi trên máy này. | Tách tiến trình, lưu đơn vị và nguồn. Kiểm tra fallback khi thiếu trường, không gán bộ nhớ bằng 0. |
| Trung bình · run_scaling.py 71–85 và model.py 75–81 | Chỉ log hash Y. Tăng độ sâu cũng thay đổi σ khởi tạo residual, số tham số và chi phí. Không thể quy tất cả chênh lệch cho độ sâu. | Ghi hash vị trí, X và Y từng mốc, kiểm tra theo cặp. Báo cáo riêng so sánh cùng token và cùng compute. |
| Thấp · [requirements.txt](../../requirements.txt), experiment.py 49–63 | Phiên bản trong requirements là khoảng, trong khi replay phụ thuộc môi trường. Không có commit Git cho snapshot này. | Lưu phiên bản chính xác, hash mã và cấu hình bên ngoài gói đóng băng. Test từ chối ghép nhầm môi trường. |

## 7. Phạm vi tệp, lệnh và quyết định

Chỉ tạo bảy tài liệu trong `docs/phase1_5/`. Ngoài tệp này có [danh mục test](test_inventory.md), [B](training_budget_scaling.md), [C](learning_rate_sensitivity.md), [D–E](compute_analysis.md), [F](stage2_readiness.md) và [manifest](experiment_manifest.json). Không sửa nguồn, test, checkpoint hay báo cáo cũ. Không có kết quả thực nghiệm mới.

Khảo sát bằng Get-ChildItem, Get-Content, Select-String, Get-FileHash, Get-PSDrive và Get-CimInstance. Lệnh git status báo thư mục chưa phải Git repository. Các lệnh sau dùng nguồn và hiện vật sẵn có tại thư mục gốc.

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONUTF8 = "1"
python -m unittest discover -s tests -v
python verify_reference.py --replay runs/replay-seed42
python summarize_phase1.py runs/phase1-study
python analyze_scaling.py runs/phase1-scaling
```

**Còn thiếu và cần duyệt.** Chưa có trần giờ máy, RAM, dung lượng, chính sách giữ checkpoint, ngân sách benchmark hoặc quyền chạy B/C. Ước tính trong B và C dựa trên máy cũ, 4 luồng CPU và chạy tuần tự. Cần duyệt giao thức chạy từ 0, tần suất diagnostics, phương thức đếm FLOPs, lựa chọn dùng lại ô LR trùng và mức tài nguyên. Chưa quyết định chuyển sang Giai đoạn II. Bước kế tiếp là chờ chỉ dẫn.

## Phụ lục · Kiểm tra độc lập đã chạy bằng Python qua stdin

Đoạn sau chỉ đọc corpus và checkpoint, không gọi train. Chạy từ thư mục gốc với Python không bật tối ưu loại bỏ assert.

```python
from pathlib import Path
from hashlib import sha256
import json, torch
from gpt_baseline import data
from gpt_baseline.experiment import load_checkpoint

root = Path("runs/phase1-scaling")
raw = data.PATH.read_bytes()
train, val = data.load_data()
assert len(raw) == 1115394
assert bytes(train.tolist()) == raw[:1003854]
assert bytes(val.tolist()) == raw[1003854:1059624]
source = raw[:1003854]
offset = 0
for x, y in data.validation_batches(val, 4, 128):
    assert torch.equal(x.flatten(), val[offset:offset+y.numel()])
    assert torch.equal(y.flatten(), val[offset+1:offset+1+y.numel()])
    offset += y.numel()
assert offset == 55769
print("corpus", sha256(raw).hexdigest(), "validation", offset)
for seed in (42, 43, 44):
    gen = torch.Generator().manual_seed(seed)
    direct = torch.Generator().manual_seed(seed)
    hx, hy, hi = sha256(), sha256(), sha256()
    duplicate = 0
    for _ in range(400):
        x, y = data.sample_batch(train, 4, 128, gen)
        starts = torch.randint(len(source)-128, (4,), generator=direct)
        hi.update(starts.numpy().astype("<i8").tobytes())
        for j, i in enumerate(starts.tolist()):
            assert bytes(x[j].tolist()) == source[i:i+128]
            labels = source[i+1:i+129]
            assert bytes(y[j].tolist()) == labels
            duplicate += source.find(labels) != i+1 or source.find(labels, i+2) >= 0
        hx.update(x.numpy().astype("<i8").tobytes())
        hy.update(y.numpy().astype("<i8").tobytes())
    print("seed", seed, "indices", hi.hexdigest(), "x", hx.hexdigest(),
          "y", hy.hexdigest(), "nonunique_y_windows", duplicate)
    for depth in (2, 4, 6, 8):
        folder = root / f"depth{depth}-seed{seed}"
        checkpoint = folder / "model.pt"
        record = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert set(record) == {"state_dict", "metadata"}
        model, cfg, info = load_checkpoint(checkpoint)
        assert cfg.seed == seed and cfg.model.layers == depth
        assert hy.hexdigest() == info["target_stream_sha256"]
        params = list(model.parameters())
        assert len({p.data_ptr() for p in params}) == len(params)
        assert all(torch.isfinite(p).all() and p.requires_grad for p in params)
        count = sum(p.numel() for p in params)
        assert count == sum(t.numel() for t in record["state_dict"].values())
        assert count == 49408 + 197120 * depth == info["parameters"]
        print(depth, seed, count, len(params), checkpoint.stat().st_size)
```
