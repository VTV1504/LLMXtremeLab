# GPT Baseline Giai đoạn I · Đối chứng ba seed

Ngày 23/12/2026 · [Số liệu gốc và thống kê](../runs/phase1-study/summary.json) · [Kế hoạch](../configs/phase1_study.json)

**Mốc so sánh trên validation là 3,5975 ± 0,0127 bits/byte** với 3 seed, trong đó ± biểu thị độ lệch chuẩn mẫu. Chỉ số càng thấp càng tốt. Seed 42 cho kết quả thấp nhất trong ba lượt. Dùng riêng lượt này sẽ đánh giá chất lượng baseline cao hơn trung bình quan sát được.

## 1. Mục tiêu

Đo độ dao động do khởi tạo, dropout và lấy mẫu dữ liệu khi giữ nguyên mô hình, corpus và số bước. Xác lập bộ dữ liệu và ngân sách đối chứng cho các so sánh CPU quy mô nhỏ trong Giai đoạn I.

## 2. Hiện trạng

[Báo cáo ban đầu](phase1.md) có seed 42 và một lượt tái lập cùng seed. Cả 52 tensor khớp hoàn toàn. Hai lượt đó chỉ đóng góp một quan sát độc lập. Đã kiểm tra lại mã nguồn, mã băm corpus, cấu hình, checkpoint và bộ kiểm thử trước khi bổ sung thí nghiệm.

## 3. Phương án đã thực hiện

| Thành phần | Quy ước đối chứng Giai đoạn I |
|---|---|
| Corpus | Tiny Shakespeare bản đã cố định SHA-256 trong kế hoạch, 1.115.394 byte |
| Tokenizer và split | Byte thô, 256 giá trị. Train 1.003.854 byte, validation 55.770 byte, test 55.770 byte theo thứ tự 90/5/5 |
| Mô hình | [GPT 1.232.128 tham số](../configs/phase1.json), 6 block độc lập, 4 head, chiều 128, context 128 |
| Ngân sách mỗi seed | 400 bước × batch 4 × 128 = 204.800 token mục tiêu, lấy mẫu có hoàn lại |
| Ngân sách cho một cấu hình | 3 seed gồm 42, 43, 44. Tổng 614.400 token mục tiêu |
| Đánh giá | Checkpoint cuối, 55.769 nhãn validation mỗi lượt, không dùng test |
| Tối ưu | AdamW, LR 0,001 cố định, weight decay 0,1 cho ma trận, clip norm 1,0, dropout 0,1 |
| Môi trường | Core i5-1135G7, 4 luồng CPU, FP32, Python 3.12.10, PyTorch 2.10.0+cpu |

## 4. Cơ sở kỹ thuật

Mỗi cấu hình mới chỉ đổi seed. Seed điều khiển khởi tạo trọng số, dropout và bộ sinh số ngẫu nhiên lấy mẫu train. Thống kê dùng trung bình số học của ba giá trị riêng và độ lệch chuẩn mẫu với mẫu số n − 1. Perplexity được lấy trung bình sau khi tính riêng cho từng lượt. Không gộp các lần đo thời gian thành seed bổ sung.

Công cụ tổng hợp kiểm tra hash, metadata, ngân sách, môi trường, giao thức và số đo thời gian từ mẫu thô. Công cụ nạp lại checkpoint để chấm lại validation. Kiểm tra trùng nguyên văn so từng cửa sổ validation gồm đầu vào và byte nhãn cuối với toàn bộ phân vùng train. Không lọc, sắp xếp lại hoặc thay đổi dữ liệu.

## 5. Tệp mới và tệp sửa

- Tạo [kế hoạch](../configs/phase1_study.json), [trình chạy](../run_phase1_study.py), [trình tổng hợp](../summarize_phase1.py), [kiểm thử](../tests/test_phase1_study.py) và báo cáo này.
- Tạo `runs/phase1-study/` gồm `plan.json`, `seed43.json`, `seed44.json`, `summary.json` và hai thư mục `seed43/`, `seed44/`. Mỗi thư mục có `model.pt`, `metrics.json`, `benchmark.json`.
- Cập nhật [README](../README.md) và `.gitignore`. Giữ nguyên mã GPT, cấu hình và tệp seed 42, dataset, tokenizer, bộ đánh giá và requirements.

## 6. Lệnh đã chạy

Khảo sát bằng `Get-ChildItem`, `Get-Content`, `Get-FileHash` và `Get-Date`. Các lệnh chính từ thư mục gốc gồm

```powershell
python verify_reference.py --replay runs/replay-seed42
python -u run_phase1_study.py --output runs/phase1-study
python summarize_phase1.py runs/phase1-study
python -m unittest discover -s tests -v
```

Trình chạy gọi `python -m gpt_baseline train` và `python -m gpt_baseline benchmark` tuần tự trong tiến trình riêng cho từng seed mới. Để lặp lại, đổi thư mục đầu ra như [hướng dẫn](../README.md). Lệnh tổng hợp có thể chạy lại tại chỗ để đối chiếu tệp đã lưu.

## 7. Kết quả kiểm thử

**16/16 kiểm thử đạt**, gồm 11 kiểm thử baseline và 5 kiểm thử mới cho tính độc lập của seed, bất biến cấu hình, độ lệch chuẩn và ngân sách, phát hiện trùng dữ liệu, kiểm tra thời gian. Chấm lại từng checkpoint cho kết quả đúng với metadata. Không tìm thấy cửa sổ validation trùng toàn bộ trong train trên **436 cửa sổ** gồm 435 cửa sổ 129 byte và một cửa sổ 90 byte. Các đoạn ngắn hơn vẫn có thể trùng.

## 8. Kết quả thực nghiệm

| Seed | Bits/byte ban đầu | Bits/byte cuối | Nat/byte cuối | Perplexity theo byte | Train (s) | CPU cộng dồn (s) |
|---|---:|---:|---:|---:|---:|---:|
| [42](../runs/phase1-seed42/metrics.json) | 8,0348 | 3,5894 | 2,4880 | 12,0366 | 36,01 | 140,44 |
| [43](../runs/phase1-study/seed43/metrics.json) | 8,0071 | 3,6121 | 2,5037 | 12,2278 | 39,54 | 153,23 |
| [44](../runs/phase1-study/seed44/metrics.json) | 7,9911 | 3,5911 | 2,4891 | 12,0508 | 38,51 | 149,86 |
| Trung bình | 8,0110 | **3,5975** | 2,4936 | **12,1051** | 38,02 | 147,84 |
| Độ lệch chuẩn mẫu | 0,0221 | 0,0127 | 0,0088 | 0,1065 | 1,82 | 6,63 |

Hai seed bổ sung dùng 409.600 token, 78,06 giây huấn luyện và 303,09 giây CPU cộng dồn. Tổng ba seed dùng 114,07 giây huấn luyện và 443,53 giây CPU cộng dồn. Các số này không gồm validation, benchmark hoặc lượt replay.

| Phiên đo | Train (token/s) | Forward 128 byte, trung vị (ms) | Greedy 32 byte, trung vị (ms) | Greedy (byte/s) | RAM đỉnh tiến trình (MiB) |
|---|---:|---:|---:|---:|---:|
| [42](../runs/phase1-seed42/benchmark.json) | 5.687 | 3,93 | 127,20 | 251,00 | 270,56 |
| [43](../runs/phase1-study/seed43/benchmark.json) | 5.179 | 4,74 | 155,65 | 210,03 | 270,59 |
| [44](../runs/phase1-study/seed44/benchmark.json) | 5.318 | 4,22 | 174,18 | 177,77 | 270,30 |

Đo batch 1, đủ context, chưa dùng KV cache. Forward đo 100 lượt sau 10 lượt khởi động. Greedy đo 20 lượt sau 2 lượt khởi động. Thông lượng tính theo thời gian trung bình của mỗi phiên. RAM gồm Python, PyTorch và bộ đệm. Mỗi checkpoint chỉ có một phiên đo nên chưa tách được ảnh hưởng của tải máy và thời điểm chạy.

## 9. Giới hạn và vấn đề còn lại

Không có lỗi kiểm thử còn tồn tại. Ba seed chỉ cho thống kê mô tả trên corpus nhỏ. Chênh lệch lớn nhất 0,0227 bits/byte giữa ba lượt không phải ngưỡng ý nghĩa thống kê. Chưa đánh giá khả năng khái quát ngoài corpus, chất lượng suy luận hoặc năng lượng. Tập test vẫn được giữ riêng.

## 10. Quyết định dựa trên giả định

Chọn 43 và 44 trước khi huấn luyện. Dùng Tiny Shakespeare làm chuẩn cho đối chứng CPU Giai đoạn I vì đã có số liệu tham chiếu và chi phí tái lập thấp. Ngân sách 204.800 token mỗi seed phục vụ so sánh ở cùng lượng dữ liệu đã xử lý. Các kiến trúc khác nhau có thể tiêu tốn lượng tính toán khác nhau dù cùng số token.

## 11. Phạm vi cần phê duyệt

Không có quyết định chờ phê duyệt trong phạm vi đối chứng trên. Cần thống nhất riêng nếu mở rộng sang corpus khác, thay đổi tokenizer, tăng đáng kể ngân sách, mở tập test hoặc chuyển sang Giai đoạn II.

## 12. Đề xuất tiếp theo

Giữ cả ba kết quả làm mốc. Với thí nghiệm so sánh sau này, chạy cùng danh sách seed và báo cáo chênh lệch bits/byte theo từng cặp, kèm số tham số, token và thời gian CPU. Nếu tốc độ là tiêu chí quyết định, đo lặp xen kẽ các cấu hình để giảm ảnh hưởng của thứ tự đo.
