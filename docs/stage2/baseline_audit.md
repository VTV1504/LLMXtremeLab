# Giai đoạn II · Báo cáo nghiên cứu cơ sở 2-0a và 2-0b

25/12/2026 · [Yêu cầu 2-0a](../../prompts/phase_2/2-0a.md) · [Yêu cầu 2-0b](../../prompts/phase_2/2-0b.md)

**Kết luận.** Đủ cơ sở để đề nghị kiểm thử Recursive GPT thuần với hai block dùng lại ba lượt. Giữ GPT 2 làm đối chứng cùng tham số và GPT 6 làm đối chứng cùng số lượt tính. Đánh giá can thiệp Recirculation trên trọng số đóng băng là một nhánh riêng. Chưa có bằng chứng mô hình mới cải thiện chất lượng, tốc độ hay khả năng suy luận.

## Mục tiêu, hiện trạng và cách thực hiện

Xác định mốc khoa học đáng tin, điểm can thiệp và giới hạn chi phí trước khi phát triển kiến trúc mới. Trước nhiệm vụ đã có GPT decoder-only, ma trận I, hiệu chỉnh I.5, snapshot và [danh mục checkpoint](../../reports/checkpoints/README.md). Mô hình chưa có đệ quy, feedback hoặc KV cache. Chọn kiểm kê chỉ đọc, xác minh tệp, test nhẹ và đo activation bằng hook tạm. Tham khảo trực tiếp [bài báo v3](https://arxiv.org/html/2608.17981v3). Phương án này kiểm được tính toàn vẹn và giả định hình học mà không cần cập nhật trọng số.

## Chất lượng đã đo ở I và I.5

Trung bình seed 42, 43, 44. Train 100 là CE 100 batch cuối với dropout. Probe là CE trên 8.192 nhãn train cố định ở eval. Validation gồm CE theo nat/byte, BPB ± SD mẫu và PPL theo byte. Nguồn [đường học I](../../runs/phase1-scaling/curves.csv), [tổng kết I](../../reports/phase1_final.md), [trung bình I.5](../../reports/phase1_5/means.csv). Không chấm lại toàn bộ ma trận trong nhiệm vụ này.

| Giai đoạn và bước | Block | Train 100 | Probe | CE val | BPB val | PPL |
|---|---:|---:|---:|---:|---:|---:|
| I · 400 | 2 | 2,5091 | 2,4782 | 2,4807 | 3,5789 ± 0,0100 | 11,950 |
| I · 400 | 4 | 2,5120 | 2,4776 | 2,4898 | 3,5921 ± 0,0141 | 12,060 |
| I · 400 | 6 | 2,5179 | 2,4876 | 2,4936 | 3,5975 ± 0,0127 | 12,105 |
| I · 400 | 8 | 2,5225 | 2,4959 | 2,4961 | 3,6011 ± 0,0051 | 12,135 |
| I.5 B · 4.000 | 2 | 1,8874 | 1,7889 | 1,9131 | **2,7600 ± 0,0127** | 6,774 |
| I.5 B · 4.000 | 4 | 1,9473 | 1,8638 | 1,9647 | 2,8345 ± 0,0474 | 7,136 |
| I.5 B · 4.000 | 6 | 1,9505 | 1,8658 | 1,9704 | 2,8427 ± 0,0116 | 7,174 |
| I.5 B · 4.000 | 8 | 1,9025 | 1,8292 | 1,9402 | 2,7991 ± 0,0186 | 6,961 |

Ở bước 4.000, [hiệu GPT 2 trừ 6](../../reports/phase1_5/paired.csv) là −0,08278 ± 0,00254 BPB, cùng dấu cả ba seed. Ở 1.000 và 2.000 bước GPT 8 dẫn với 3,3391 và 3,0684 BPB. [I.5, mục 5–7](../../reports/phase1_5/final.md) ghi GPT 2 dẫn ở cả ba ngân sách FLOPs đã thử. LR 0,003 làm đảo hạng 2 và 6 trong pilot seed 42. Tất cả còn giảm loss tới mốc cuối. Chưa xác định hội tụ, LR tối ưu tổng quát hoặc tính dư thừa của block sâu. I.5 chạy từ đầu và khớp 12 điểm I bước 400 theo báo cáo trước. Không tính hai lần cùng quỹ đạo.

## Tốc độ và bộ nhớ lịch sử

Trung bình ba phiên mỗi ô. CPU Intel Core i5-1135G7, bốn luồng, FP32. Batch inference 1, prompt 128 byte, không cache. Forward lấy median sau 10 warmup và 100 lượt đo. Greedy sinh 32 byte sau 2 warmup và 20 lượt đo. RAM là peak working set Windows của cả tiến trình, I.5 tính cả việc nạp checkpoint đầy đủ. Dấu — là thiếu phép đo. Nguồn [I, mục 8](../../reports/phase1_final.md) và [I.5, mục 8](../../reports/phase1_5/final.md).

| Giai đoạn | Block | Giây train | Token/s train | Forward ms | Greedy byte/s | RAM train / inference MiB |
|---|---:|---:|---:|---:|---:|---:|
| I | 2 | 13,94 | 14.694 | 1,47 | 610,2 | — / 263,9 |
| I | 4 | 26,78 | 7.652 | 2,81 | 337,2 | — / 267,7 |
| I | 6 | 39,31 | 5.221 | 4,09 | 223,9 | — / 270,6 |
| I | 8 | 54,14 | 3.784 | 5,50 | 160,4 | — / 273,4 |
| I.5 B | 2 | 151,32 | 13.557 | 1,46 | 646,0 | 309,8 / 271,4 |
| I.5 B | 4 | 277,50 | 7.382 | 2,76 | 361,0 | 338,2 / 277,9 |
| I.5 B | 6 | 414,97 | 4.941 | 4,18 | 202,8 | 364,9 / 282,9 |
| I.5 B | 8 | 562,60 | 3.644 | 5,46 | 165,7 | 391,8 / 290,2 |

Benchmark trước đây gồm dự đoán byte, độ sâu, học theo ngân sách, độ nhạy LR, gradient, activation, Pareto và thông lượng. Chưa có benchmark suy luận được kiểm soát, prefill tuần tự hay decode có cache.

## Checkpoint và tái lập

**Đã kiểm 136/136 tệp .pt**, tổng 1.395.103.974 byte. Tập đường dẫn khớp [index.csv](../../reports/checkpoints/index.csv), duy nhất, đúng kích thước và SHA-256, có tệp receipt và metrics tương ứng. Không tính ZIP xuất lại như lượt mới.

- I có 16 bản gpt-phase1-v1 ở bước 400 gồm 12 bản lưới, ba bản nghiên cứu và một replay. Chỉ có state_dict và metadata. Thiếu AdamW, RNG và sampler để tiếp tục chính xác.
- I.5 có 96 bản B ở bước 0, 100, 200, 300, 400, 1.000, 2.000, 4.000 và 24 bản C bổ sung. Hai ô C ở LR 0,001 dùng lại B. Các bản phase1_5_v1 hỗ trợ phục hồi đầy đủ qua Trainer.restore, trình điều phối không tự ghi tiếp vào thư mục cũ. Chưa thử resume mới. Điểm chỉ đo theo FLOPs không mặc nhiên có checkpoint.
- Chọn trước B bước 4.000 cho F1, cả ba seed, không chọn checkpoint theo điểm tốt nhất. [Manifest](../../baseline_manifest.json) ghi sáu đường dẫn 2 và 6 block, checksum, 16 dòng chất lượng B, cấu hình, môi trường, split, chỉ mục và hash 42 tệp nguồn, cấu hình, kiểm thử, bằng chứng.

## Lệnh và kiểm tra thực tế

Từ thư mục gốc, đặt PYTHONUTF8 và PYTHONDONTWRITEBYTECODE bằng 1. Khảo sát qua Get-Location, Get-ChildItem, Get-Content, Select-String, python --version và git status --short. Git báo thư mục chưa có repository. Không có commit để gắn vào manifest. Dùng hash và snapshot.

```powershell
python verify_reference.py --replay runs/replay-seed42
python -c "from phase1_5.verify import frozen_check; print(frozen_check())"
```

- Bản tham chiếu khớp nguồn, cấu hình và metric. Replay khớp validation và toàn bộ 52 tensor. frozen_check xác minh archive và 109 tệp theo quy tắc loại manifest động của chương trình.
- Dùng `python -` qua stdin với unittest discovery trong tests. **24/24 test được chọn đạt**. Bỏ bốn test có bước cập nhật trọng số gồm test_resume_exact, test_diagnostics_and_original, test_monitoring_does_not_change_weights và test_reproducibility_reload_and_no_overwrite. Các test checkpoint tạm chỉ dùng trạng thái bước 0. Lần này không chạy lại đủ 28 test.
- Mã tạm qua stdin đọc metadata package, băm corpus và các tệp, tính trung bình CSV, tạo JSON, gọi checked cho 12 bản B cuối, kiểm tham số, hook và SDPA. [Chi tiết phép đo mới](recirculation_feasibility.md). Dùng web và urllib đọc bản HTML và kiểm tra neo nguồn. Endpoint PDF không mở qua công cụ web, thư viện fitz cục bộ thiếu frontend. Dùng toàn văn HTML v3 và cấu trúc SVG hình 3. Không cài thêm thư viện.

## Tệp mới, quyết định và giới hạn

Bộ báo cáo này gồm tám tài liệu và một manifest. Không thay mã, test, cấu hình, checkpoint, báo cáo cũ hay dữ liệu. Không để lại script tạm.

| Sản phẩm | Nội dung |
|---|---|
| [baseline_audit.md](baseline_audit.md) | Báo cáo tổng hợp và nhật ký chung |
| [architecture_inventory.md](architecture_inventory.md) | Module, entry point, tham số, train và inference |
| [implementation_plan.md](implementation_plan.md) | Các bước tích hợp tối thiểu và điều kiện duyệt |
| [baseline_manifest.json](../../baseline_manifest.json) | Định danh hiện vật và dữ liệu máy đọc được |
| [recirculation_paper_analysis.md](recirculation_paper_analysis.md) | Cơ chế, bằng chứng và giới hạn của bài báo |
| [recirculation_feasibility.md](recirculation_feasibility.md) | Phép thử tạm, lịch tham chiếu và cache |
| [hybrid_architecture_design.md](hybrid_architecture_design.md) | M0–M6, tách M3-A và M3-B |
| [hybrid_experiment_matrix.md](hybrid_experiment_matrix.md) | Pilot, đối chứng, chi phí và benchmark |
| [hybrid_risk_assessment.md](hybrid_risk_assessment.md) | Rủi ro, điều kiện dừng và kiểm thử đề xuất |

**Giả định và vấn đề còn mở.** Giữ nguyên byte, vị trí, split, thước đo và CPU cũ. Việc suy rộng từ Gemma sang GPT nhỏ, dung sai cache, thời gian chạy, hiệu quả feedback và khả năng tổng quát đều chưa được xác minh. CLI evaluate chỉ in điểm đối chiếu, cần kiểm riêng. Peak RAM phụ thuộc Windows. Bộ test cuối vẫn khóa.

**Đang đề xuất.** Phê duyệt trước thiết kế M1 và các kiểm thử nhỏ trong bước 1–3 của kế hoạch. Chốt riêng ngân sách huấn luyện, lịch M2, dữ liệu mới và phân tích tương tác trước khi chạy. Đã dừng tại 2-0a và 2-0b. Chưa triển khai 2-1, huấn luyện hay đánh giá mô hình mới.
