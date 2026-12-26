# Báo cáo cuối Giai đoạn I · GPT Baseline

**LLMXtremeLab · Tháng 1–4 của roadmap · 23/12/2026**

[Bản PDF bốn trang](phase1_final.pdf) · [12 lượt thực nghiệm](../runs/phase1-scaling/runs.csv) · [60 điểm đo](../runs/phase1-scaling/curves.csv) · [Thống kê JSON](../runs/phase1-scaling/summary.json)

## 1. Mục tiêu và kết luận

Xây dựng một GPT decoder-only có thể tái lập để đo hiệu quả của việc tăng độ sâu. Câu hỏi thực nghiệm là liệu thêm block có giảm bits/byte khi mỗi mô hình xử lý cùng số token hay không. Chỉ số thấp hơn cho thấy dự đoán tốt hơn.

**Kết quả không ủng hộ giả thuyết tăng độ sâu sẽ cải thiện chất lượng trong ngân sách này.** GPT 2 block đạt 3,5789 ± 0,0100 bits/byte và thấp hơn GPT 6 block ở cả ba seed. Trung bình chênh lệch là 0,0186 bits/byte. GPT 2 block dùng ít hơn 64,0% tham số và mất ít hơn 64,5% thời gian huấn luyện trên máy đo. Giữ GPT 6 block làm mốc lịch sử và ghi nhận GPT 2 block là đối chứng chi phí thấp cho đúng ngân sách này.

## 2. Hiện trạng và phạm vi

Roadmap đặt mục tiêu xây dựng GPT Baseline, có mã nguồn, kết quả và tài liệu tái lập cho Giai đoạn I. Bảng dưới đây ánh xạ sản phẩm vào bốn tháng theo nội dung công việc. Đây là cách tổ chức báo cáo, không hàm ý đã vận hành dự án trong bốn tháng thực tế.

| Mốc | Sản phẩm đã hoàn thành | Bằng chứng |
|---|---|---|
| Tháng 1 | Định nghĩa bài toán dự đoán byte, đơn vị đo, phân vùng dữ liệu và kiểm tra rò rỉ | [Giao thức](../gpt_baseline/data.py) |
| Tháng 2 | GPT Pre-LN, huấn luyện, sinh tự hồi quy và checkpoint | [Báo cáo baseline](phase1.md) |
| Tháng 3 | Đối chứng ba seed, chi phí CPU, kiểm tra tính tái lập | [Báo cáo ba seed](phase1_study.md) |
| Tháng 4 | Đường học, thí nghiệm độ sâu, so sánh theo cặp seed và tổng kết | [Kế hoạch](../configs/phase1_scaling.json) |

Trước lượt cuối, đã có ba checkpoint GPT 6 block và một bản chạy lại seed 42. Chưa có điểm đo giữa quá trình huấn luyện. Đã chạy lại GPT 6 block cùng các độ sâu còn lại. Mỗi độ sâu chỉ có ba quan sát độc lập. Các lượt chạy cũ không được cộng vào cỡ mẫu.

## 3. Phương án đã triển khai

- **Dữ liệu** dùng [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt), SHA-256 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`. Tokenizer ánh xạ trực tiếp mỗi byte thành một trong 256 ID. Chia liên tiếp trước khi tạo cửa sổ. Train 1.003.854 byte, validation 55.770 byte, test 55.770 byte. Không dùng test.
- **Mô hình** có 2, 4, 6 hoặc 8 Transformer block Pre-LN độc lập, chiều 128, 4 head × 32, causal SDPA, learned positional embedding, MLP 512 với GELU, dropout 0,1. Token embedding dùng chung với lớp dự đoán. Số tham số bằng 49.408 + 197.120 × số block. Các phép chiếu ở nhánh residual dùng cùng quy tắc khởi tạo phụ thuộc độ sâu.
- **Huấn luyện** dùng AdamW với β₁ = 0,9, β₂ = 0,95, LR cố định 0,001, weight decay 0,1 trên ma trận và clip norm 1. Mỗi seed chạy 400 bước, mỗi bước 4 mẫu × 128 nhãn. Lấy mẫu có hoàn lại. 204.800 là số nhãn đã xử lý, có thể lặp vị trí trong corpus.
- **Môi trường** dùng Intel Core i5-1135G7, Windows 11, CPU FP32, 4 luồng PyTorch, Python 3.12.10, PyTorch 2.10.0+cpu, psutil 7.2.2 và matplotlib 3.10.9.

## 4. Cơ sở kỹ thuật

Đổi duy nhất độ sâu trong mỗi nhóm seed. Mỗi model có bộ sinh số riêng cho lấy mẫu dữ liệu, nhờ đó kích thước mô hình không làm thay đổi chuỗi nhãn. Kiểm tra SHA-256 của toàn bộ nhãn theo thứ tự đã dùng. Cùng seed cho phép ghép cặp theo dữ liệu nhưng không bảo đảm trọng số khởi tạo hoặc mặt nạ dropout trùng giữa các độ sâu.

Tại bước 0, 100, 200, 300, 400, tắt dropout để đo trên 8.192 nhãn đầu tiên của train và toàn bộ 55.769 nhãn validation. Mỗi cửa sổ validation khởi động lại vị trí, mỗi nhãn được tính đúng một lần kể cả phần dư. Loss là cross-entropy trung bình theo nhãn, đơn vị nat/byte. Bits/byte = loss / ln(2). Perplexity = exp(loss). Các phép biến đổi thực hiện riêng từng lượt trước khi lấy trung bình số học. Độ lệch chuẩn mẫu dùng mẫu số n − 1. Chấm checkpoint bước cuối, không chọn bước theo kết quả.

## 5. Tệp và sản phẩm

| Tệp | Vai trò |
|---|---|
| [configs/phase1_scaling.json](../configs/phase1_scaling.json), [run_scaling.py](../run_scaling.py) | Lịch chạy xen kẽ các độ sâu và ghi đường học |
| [analyze_scaling.py](../analyze_scaling.py), [render_phase1.py](../render_phase1.py) | Benchmark, kiểm chứng, xuất thống kê và dựng PDF |
| [tests/test_scaling.py](../tests/test_scaling.py) | Bốn kiểm thử bổ sung |
| [runs/phase1-scaling/](../runs/phase1-scaling/) | Kế hoạch kèm hash trình chạy, 12 thư mục con chứa model.pt, metrics.json và benchmark.json, hai bảng CSV và summary.json |
| [README.md](../README.md), `.gitignore`, `.gitattributes` | Hướng dẫn tái lập, lưu kết quả và quy ước xuống dòng |
| [Bản PDF](phase1_final.pdf) và báo cáo Markdown này | Tổng kết Giai đoạn I |

Giữ nguyên mã `gpt_baseline/`, cấu hình gốc, dữ liệu, requirements và các checkpoint đã có.

## 6. Lệnh chính đã thực thi

Khảo sát bằng `Get-ChildItem`, `Get-Content`, `Get-FileHash` và `Get-PSDrive`.

```powershell
python verify_reference.py
python summarize_phase1.py runs/phase1-study
python -u run_scaling.py --output runs/phase1-scaling
python -m unittest discover -s tests -v
python -u analyze_scaling.py runs/phase1-scaling --benchmark
python analyze_scaling.py runs/phase1-scaling
python render_phase1.py --output reports/phase1_final.pdf --preview runs/phase1-preview
```

Đây là lịch sử thực thi. Dùng thư mục mới khi tái lập theo [README](../README.md) để bảo vệ kết quả.

## 7. Kiểm thử và kiểm chứng

- **20/20 kiểm thử đạt** gồm 11 kiểm thử nền tảng, 5 cho giao thức ba seed và 4 cho thí nghiệm độ sâu. Kiểm tra tính nhân quả, tách mẫu, trọng số độc lập, xử lý phần dư, thống kê, ngân sách, phát hiện lệch chuỗi nhãn và bảo vệ tệp.
- **12/12 checkpoint** nạp lại khớp chỉ số validation và mẫu train cố định ở bước 400. Cả ba lượt GPT 6 block khớp chính xác 52 tensor mỗi lượt với checkpoint gốc. Các phép đo giữa chừng giữ nguyên kết quả tham chiếu.
- Cả bốn độ sâu nhận cùng chuỗi nhãn trong từng seed. Ba seed có ba chuỗi khác nhau. [Kiểm tra dữ liệu](phase1_study.md) tìm thấy 0/436 cửa sổ validation trùng nguyên văn trong train. Kiểm tra này không loại trừ các đoạn trùng ngắn hơn.

## 8. Kết quả thực nghiệm

### Chất lượng tại bước 400

| Block | Tham số | Validation loss (nat/byte) | Bits/byte | Perplexity |
|---:|---:|---:|---:|---:|
| 2 | 443.648 | 2,4807 ± 0,0069 | 3,5789 ± 0,0100 | 11,950 ± 0,083 |
| 4 | 837.888 | 2,4898 ± 0,0098 | 3,5921 ± 0,0141 | 12,060 ± 0,118 |
| 6 | 1.232.128 | 2,4936 ± 0,0088 | 3,5975 ± 0,0127 | 12,105 ± 0,107 |
| 8 | 1.626.368 | 2,4961 ± 0,0035 | 3,6011 ± 0,0051 | 12,135 ± 0,043 |

Chênh lệch bits/byte tính bằng điểm của mô hình đang xét trừ điểm GPT 6 block. Giá trị âm có lợi cho mô hình đang xét.

| Block | Seed 42 | Seed 43 | Seed 44 | Trung bình ± SD |
|---:|---:|---:|---:|---:|
| 2 | -0,0220 | -0,0274 | -0,0063 | -0,0186 ± 0,0109 |
| 4 | -0,0124 | -0,0177 | +0,0139 | -0,0054 ± 0,0169 |
| 8 | +0,0171 | -0,0116 | +0,0053 | 0,0036 ± 0,0144 |

### Đường học

Bits/byte validation trung bình theo bước.

| Block | 0 | 100 | 200 | 300 | 400 |
|---:|---:|---:|---:|---:|---:|
| 2 | 7,9839 | 3,7553 | 3,6533 | 3,5994 | 3,5789 |
| 4 | 8,0107 | 3,7928 | 3,6679 | 3,6139 | 3,5921 |
| 6 | 8,0110 | 3,8125 | 3,6902 | 3,6282 | 3,5975 |
| 8 | 8,0074 | 3,8247 | 3,7038 | 3,6516 | 3,6011 |

Chi tiết GPT 6 block. Train 100 là trung bình loss của 100 batch huấn luyện gần nhất, có dropout. Mẫu train cố định tắt dropout, chỉ dùng để theo dõi và không đại diện cho toàn bộ train.

| Bước | Token | Train 100 | Loss mẫu train cố định | Validation loss | Perplexity validation |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | — | 5,5545 | 5,5528 | 257,978 |
| 100 | 51.200 | 3,0446 | 2,6157 | 2,6426 | 14,055 |
| 200 | 102.400 | 2,6003 | 2,5433 | 2,5579 | 12,909 |
| 300 | 153.600 | 2,5490 | 2,5049 | 2,5148 | 12,365 |
| 400 | 204.800 | 2,5179 | 2,4876 | 2,4936 | 12,105 |

Ở GPT 6 block, mức giảm trung bình từ bước 300 đến 400 là 0,0306 bits/byte. Do validation vẫn giảm ở đoạn cuối, dữ liệu chưa chứng minh mô hình hội tụ. Không thể suy ra thứ hạng khi tăng ngân sách.

### Chi phí và tốc độ

| Block | Train (giây) | CPU (giây) | Train (token/s) | Forward (ms) | Greedy (byte/s) | RAM đỉnh (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 13,94 ± 0,37 | 54,50 | 14694 | 1,47 ± 0,07 | 610,2 ± 101,9 | 263,9 |
| 4 | 26,78 ± 0,81 | 104,45 | 7652 | 2,81 ± 0,12 | 337,2 ± 33,8 | 267,7 |
| 6 | 39,31 ± 2,21 | 151,74 | 5221 | 4,09 ± 0,14 | 223,9 ± 26,2 | 270,6 |
| 8 | 54,14 ± 1,16 | 211,29 | 3784 | 5,50 ± 0,14 | 160,4 ± 14,2 | 273,4 |

Mỗi cột là trung bình ba phiên. Dấu ± chỉ độ lệch chuẩn mẫu. Forward đo trung vị mỗi phiên, 10 lượt khởi động và 100 lượt đo. Greedy sinh 32 byte nối tiếp, 2 lượt khởi động và 20 lượt đo, không dùng KV cache. Cả hai dùng batch 1 và prompt 128 byte. RAM đỉnh tính cả Python và PyTorch.

Tổng 12 lượt xử lý **2.457.600 token**, mất 402,51 giây cho vòng huấn luyện, tương ứng 1565,94 giây CPU cộng dồn qua các luồng. Khi tính cả các lần đánh giá trong quá trình train, thời gian là 486,84 giây. Các số này chưa gồm thời gian khởi động, ghi checkpoint, benchmark suy luận, kiểm chứng lại hoặc các thí nghiệm cũ. Thời gian train có cả thao tác ghi nhận loss và băm chuỗi nhãn.

## 9. Giới hạn và vấn đề còn lại

- Chỉ có ba seed và một corpus nhỏ bằng tiếng Anh. Các thống kê mô tả chưa đủ để khẳng định ý nghĩa thống kê hoặc ưu thế chung của mô hình nông. Chất lượng sinh văn bản của bản gốc còn hạn chế.
- Khi tăng độ sâu, cả số tham số và chi phí đều tăng. Phép so sánh giữ cố định số token và lịch học. Chưa phân tách ảnh hưởng của độ sâu khỏi số tham số, quy mô khởi tạo và mức tối ưu phù hợp từng cấu hình.
- Một phiên benchmark cho mỗi checkpoint còn chịu ảnh hưởng thứ tự chạy, tải máy và nhiệt độ. Không đo năng lượng. Chỉ lưu trọng số cuối, nên muốn chấm lại các mốc trung gian cần chạy lại huấn luyện.
- **Chưa thực hiện** đánh giá test, MMLU, GSM8K, HumanEval, đo độ sâu suy luận hoặc huấn luyện quy mô lớn. Kết quả hiện tại không cho phép kết luận về các năng lực này.

## 10. Các quyết định dựa trên giả định

Dùng Tiny Shakespeare làm đối chứng CPU của Giai đoạn I. Chọn lịch đo cách 100 bước, mẫu train cố định 8.192 nhãn và thứ tự xen kẽ trong kế hoạch để cân bằng chi phí đo và độ chi tiết. Cách chọn mẫu ở đầu train có thể khiến loss trên mẫu này phản ánh đặc điểm riêng của đoạn văn. Chỉ số chính vẫn là bits/byte trên toàn bộ validation.

## 11. Phạm vi hoàn thành và nội dung cần duyệt

**Đã hoàn thành** các hạng mục Giai đoạn I đã thống nhất. Giữ nguyên mốc GPT 6 block và tập test dự phòng. Không có quyết định chờ duyệt để sử dụng các kết quả này. Chuyển giai đoạn, thay đổi dữ liệu, tăng đáng kể ngân sách hoặc mở tập test cần quyết định riêng của người nghiên cứu.

## 12. Bước tiếp theo đang đề xuất

Nếu chuyển sang Giai đoạn II, nên dùng hai đối chứng riêng. GPT 6 block cho phép đối chiếu ở cùng số lần thực thi block. GPT 2 block cho phép đối chiếu ở cùng số tham số khi thử nghiệm một cặp block dùng chung trọng số qua ba lượt. Ghi riêng chênh lệch bits/byte, số tham số và chi phí thực đo trên từng seed. Chưa triển khai kiến trúc đệ quy, adaptive halting hoặc lượng tử hóa.
