# GPT Baseline Giai đoạn I · Báo cáo ngày 23/12/2026

**Đã thực hiện** huấn luyện, đo hiệu năng CPU, đánh giá validation và tái lập cùng seed. Sau 400 bước, perplexity theo byte giảm từ **262,24 xuống 12,04**. Đây là mốc đối chứng nhỏ cho dự đoán byte trên Tiny Shakespeare. Mẫu sinh chưa mạch lạc.

## 1. Mục tiêu

Xây dựng một GPT decoder-only đơn giản để đối chiếu chất lượng dự đoán token, chi phí và tốc độ trong các thí nghiệm sau. Giả thuyết kiểm tra là mô hình với các block độc lập có thể giảm cross-entropy trên văn bản giữ riêng trong ngân sách 204.800 token và cho kết quả lặp lại trên cùng môi trường.

## 2. Hiện trạng ban đầu

Thư mục chỉ có `AGENTS.md` và `requirements.txt`, chưa có Git, mã nguồn, tokenizer, dữ liệu, checkpoint hoặc kiểm thử. Phần I trong roadmap DOCX yêu cầu code, báo cáo và kết quả có thể tái lập cho tháng 1–4. Tài liệu liệt kê benchmark chung cho 30 tháng, chưa quy định corpus, số tham số hay ngưỡng đạt cho Giai đoạn I. Các gói áp dụng cho Windows đã có sẵn.

## 3. Phương án đã triển khai

| Thành phần | Cấu hình |
|---|---|
| Kiến trúc | 6 Transformer block Pre-LN độc lập, residual, LayerNorm cuối |
| Attention | 4 head × 32 chiều, QKV gộp, causal SDPA |
| Embedding | 256 giá trị byte, vị trí học được, context 128, chiều 128 |
| MLP | 128 → 512 → 128, GELU, linear không bias |
| Chính quy hóa | Dropout 0,1 ở embedding, attention và các nhánh residual |
| Tham số học được | 1.232.128, gồm 32.768 token embedding, 16.384 vị trí, 6 × 197.120 mỗi block và 256 ở LayerNorm cuối |
| Dung lượng | Trọng số FP32 4.928.512 byte, tương đương 4,70 MiB. Tệp checkpoint 4.948.615 byte |
| Tối ưu | AdamW, β₁ 0,9, β₂ 0,95, LR cố định 0,001, weight decay 0,1 cho ma trận, clip norm 1,0 |
| Ngân sách mỗi lượt | Seed 42, batch 4 × 128, 400 bước, 204.800 mục tiêu lấy mẫu có hoàn lại |
| Máy đo | Intel Core i5-1135G7, 4 luồng PyTorch, Windows 11, Python 3.12.10, PyTorch 2.10.0+cpu, psutil 7.2.2 |

## 4. Cơ sở kỹ thuật và quy ước đo

Mỗi block có trọng số riêng để giữ mốc độ sâu thông thường. Lớp dự đoán dùng chung ma trận với token embedding, giảm 32.768 tham số. SDPA áp dụng mặt nạ nhân quả. Các mẫu nằm trên các hàng riêng, không lưu trạng thái giữa lượt gọi. Kích thước nhỏ cho phép chạy lại nhanh trên CPU. Chưa khảo sát cấu hình tối ưu toàn cục.

[Corpus Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) có 1.115.394 byte. SHA-256 là `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`. Đọc nguyên byte, không chuẩn hóa xuống dòng, không cần học từ vựng. Chia theo thứ tự trước khi tạo cửa sổ.

| Phân vùng | Khoảng byte, đầu gồm và cuối loại | Số byte | Sử dụng |
|---|---|---:|---|
| Train | [0, 1003854) | 1.003.854 | Cửa sổ ngẫu nhiên 129 byte, nhãn dịch 1 |
| Validation | [1003854, 1059624) | 55.770 | Đo trước và sau huấn luyện |
| Test | [1059624, 1115394) | 55.770 | Giữ kín, chưa chấm |

Mỗi cửa sổ validation bắt đầu lại vị trí từ 0. Các cửa sổ liền nhau dùng chung một byte tại biên làm ngữ cảnh. Chấm mỗi nhãn một lần, kể cả phần dư 89 nhãn. Tổng 55.769 nhãn vì byte đầu tiên làm ngữ cảnh. Tắt dropout, lấy tổng negative log-likelihood chia số nhãn để có loss L. Perplexity bằng exp(L), bits/byte bằng L chia ln(2). Giữ checkpoint bước cuối, không chọn bước dựa trên test. Chia theo vị trí loại trừ cửa sổ vượt biên, không bảo đảm loại bỏ câu trùng tự nhiên trong tác phẩm.

## 5. Tệp được tạo

| Đường dẫn | Nội dung |
|---|---|
| `gpt_baseline/__init__.py`, `__main__.py`, `model.py`, `data.py`, `experiment.py`, `benchmark.py` | Gói Python, CLI, GPT, dữ liệu, huấn luyện và đo |
| [configs/phase1.json](../configs/phase1.json) | Cấu hình tham chiếu |
| `tests/__init__.py`, `tests/test_baseline.py`, `verify_reference.py` | Kiểm thử ngoại tuyến và đối chiếu kết quả |
| `data/tinyshakespeare.txt` | Bản cục bộ, có thể tải lại |
| `runs/phase1-seed42/` | [Checkpoint](../runs/phase1-seed42/model.pt), [metrics](../runs/phase1-seed42/metrics.json), [benchmark và mẫu thời gian](../runs/phase1-seed42/benchmark.json) |
| `runs/replay-seed42/` | `model.pt` và `metrics.json` của lượt xác minh cục bộ |
| `.gitignore`, `.gitattributes`, `README.md`, `reports/phase1.md` | Quy tắc lưu tệp, hướng dẫn và báo cáo |

Giữ nguyên `AGENTS.md`, `requirements.txt` và roadmap. Các tệp trong thư mục chạy gốc được giữ lại khi đưa dự án vào Git. Bản tải dữ liệu và lượt replay được bỏ qua.

## 6. Lệnh đã thực thi

Khảo sát bằng `Get-ChildItem -Force`, `git status --short --branch`, `Get-Content`, Python zipfile và ElementTree đọc DOCX, `Get-CimInstance`, `python -m pip list`, `python -m pip install --dry-run --no-index -r requirements.txt -q` và `Get-FileHash`. Kiểm tra forward với tensor đầu vào [4, 128] cho logits [4, 128, 256].

```powershell
python -m gpt_baseline prepare
python -m gpt_baseline train --output runs/phase1-seed42
python -m unittest discover -s tests -v
python -m gpt_baseline evaluate runs/phase1-seed42/model.pt
python -m gpt_baseline generate runs/phase1-seed42/model.pt --prompt "ROMEO:" --count 128
python -m gpt_baseline benchmark runs/phase1-seed42/model.pt --output runs/phase1-seed42/benchmark.json
python -m gpt_baseline train --output runs/replay-seed42
python verify_reference.py --replay runs/replay-seed42
```

Các lệnh trên ghi nhận lịch sử. Để chạy lại trong thư mục mới, dùng [README](../README.md).

## 7. Kiểm thử thực tế

**11/11 kiểm thử đạt.** Bao gồm tính nhân quả của prefix, độc lập giữa mẫu và lượt gọi, tách trọng số giữa block, gradient qua embedding dùng chung, kích thước mô hình, cấu hình sai, sinh vượt context, ranh giới dữ liệu, checksum, đếm và tính trọng số validation, tái lập và chặn ghi đè.

Nạp lại checkpoint cho đúng các chỉ số validation đã lưu. Lượt huấn luyện thứ hai khớp chính xác cả **52 tensor** và các chỉ số validation trước và sau. SHA-256 hai tệp checkpoint khác nhau vì metadata có thời gian đo. Hai lượt cùng seed chỉ kiểm tra tái lập trên cùng máy.

## 8. Kết quả thực nghiệm

| Validation | Trước huấn luyện | Bước 400 |
|---|---:|---:|
| Cross-entropy, nat/byte | 5,56927 | 2,48795 |
| Bits/byte | 8,03476 | 3,58936 |
| Perplexity theo byte | 262,2424 | 12,0366 |

| Chi phí | Lượt tham chiếu | Lượt tái lập |
|---|---:|---:|
| Thời gian huấn luyện | 36,01 s | 41,18 s |
| Thời gian CPU cộng dồn | 140,44 s | 158,34 s |
| Huấn luyện và hai lần validation | 38,94 s | 44,01 s |
| Tốc độ huấn luyện | 5.687 token/s | 4.973 token/s |

Đo suy luận trên tiến trình riêng sau khi nạp checkpoint, batch 1, FP32, prompt tổng hợp gồm các byte từ 0 đến 127. Thông lượng bằng số token mỗi lần chia thời gian trung bình. P95 theo thứ hạng gần trên. Đo greedy có trượt context đủ 128 byte mỗi bước, chưa dùng KV cache.

| Phép đo | Khởi động / lượt đo | Trung vị | P95 | Thông lượng |
|---|---:|---:|---:|---:|
| Forward đồng thời 128 vị trí | 10 / 100 | 3,93 ms | 5,20 ms | 31.587 token đầu vào/s |
| Sinh tuần tự 32 byte | 2 / 20 | 127,20 ms | 141,68 ms | 251 byte mới/s |

RSS cuối phép đo 269,85 MiB. Peak working set của cả tiến trình 270,56 MiB, bao gồm Python, PyTorch và bộ đệm. Mẫu thật với prompt `ROMEO:`, temperature 0,8 bắt đầu bằng `Bis aris thas ar fe, k mirepornowe`. Loss giảm, nhưng văn bản chưa mạch lạc.

## 9. Lỗi và giới hạn

Lệnh kiểm tra replay đầu tiên chạy khi lượt thứ hai chưa ghi xong metrics. Đã thêm thông báo rõ hơn và xác nhận lại sau khi hoàn tất. Máy không có `nvidia-smi` và PyTorch là bản CPU. Không có lỗi kiểm thử còn tồn tại.

**Chưa thực hiện** đánh giá tập test, nhiều seed độc lập, đo năng lượng, MMLU, GSM8K, HumanEval, độ sâu suy luận hoặc ablation. Chưa có bằng chứng về năng lực suy luận hay chất lượng ngoài corpus. Perplexity này phụ thuộc vào đơn vị byte và quy ước context, không so trực tiếp với perplexity của tokenizer BPE.

## 10. Các giả định

Quy mô CPU, tokenizer byte, corpus tiếng Anh, tỷ lệ 90/5/5, lịch học và ngân sách là lựa chọn ban đầu vì roadmap để mở các thông số này. Mốc hiện tại phù hợp để so sánh nhanh trên cùng giao thức. Chưa xác lập bộ dữ liệu chuẩn dài hạn.

## 11. Nội dung cần phê duyệt

Chưa có quyết định nào cản trở việc sử dụng checkpoint này. Cần thống nhất trước khi thay đổi giao thức đối chứng, chọn corpus chính thức khác, mở tập test cuối hoặc tăng ngân sách huấn luyện đáng kể.

## 12. Bước tiếp theo đang đề xuất

Trong Giai đoạn I, giữ nguyên mốc seed 42, bổ sung hai seed độc lập với cùng ngân sách để báo cáo trung bình và độ lệch chuẩn của bits/byte. Khi so sánh tốc độ, chạy nhiều phiên trên cùng máy và cùng số luồng. Tách riêng kết quả của bất kỳ giao thức mới nào.
