# GPT Baseline · Giai đoạn I

**[Báo cáo cuối Giai đoạn I (PDF)](reports/phase1_final.pdf)** · [Phương pháp và kết quả chi tiết](reports/phase1_final.md) · [12 lượt chạy](runs/phase1-scaling/runs.csv) · [60 điểm đo](runs/phase1-scaling/curves.csv)

GPT nhỏ dự đoán byte kế tiếp, chạy bằng PyTorch trên CPU. [Báo cáo thí nghiệm](reports/phase1.md) trình bày phương pháp, giới hạn và kết quả đo. [Cấu hình tham chiếu](configs/phase1.json) và [checkpoint](runs/phase1-seed42/model.pt) đi kèm giúp đối chiếu các lần chạy sau.

## Thí nghiệm độ sâu và đường học

Ma trận 2, 4, 6, 8 block × 3 seed dùng [lịch đo](configs/phase1_scaling.json) và cùng ngân sách token. Các checkpoint trong `runs/phase1-scaling/` dùng chung CLI với GPT gốc. Mỗi lệnh dưới đây chạy từ thư mục gốc. Môi trường tham chiếu có thêm matplotlib 3.10.9 để dựng báo cáo.

Để kiểm tra số liệu và dựng lại PDF vào tệp mới, chạy

```powershell
python -m gpt_baseline prepare
python -m unittest discover -s tests -v
python verify_reference.py
python summarize_phase1.py runs/phase1-study
python analyze_scaling.py runs/phase1-scaling
python render_phase1.py --output runs/phase1-report-copy.pdf
```

Lệnh phân tích kiểm tra từng hash và chỉ số, chấm lại checkpoint cuối, so sánh chuỗi nhãn theo seed, đối chiếu tensor GPT 6 block với ba checkpoint ban đầu và xác nhận CSV/JSON. Các điểm giữa đường học được ghi trực tiếp khi train. Chỉ lưu trọng số bước cuối. Trình dựng báo cáo đọc bộ số liệu gốc đã xác minh và dùng phần diễn giải của báo cáo Giai đoạn I.

Để huấn luyện lại toàn bộ 12 lượt trên cùng môi trường, dành ngân sách 2.457.600 token và chọn thư mục mới.

```powershell
python run_scaling.py --output runs/scaling-repeat-01
python analyze_scaling.py runs/scaling-repeat-01 --benchmark
```

Cờ `--benchmark` đo các phiên suy luận còn thiếu trong tiến trình riêng trước khi tổng hợp. Khi không có cờ, công cụ chỉ dùng các bản đo đã lưu. Kết quả gồm `summary.json`, `curves.csv` và `runs.csv`. Bảo toàn mã `run_scaling.py` vì kế hoạch đã ghi SHA-256 của tệp này.

## Đối chứng ba seed

[Kế hoạch](configs/phase1_study.json) cố định Tiny Shakespeare theo byte, cách chia 90/5/5, các seed 42, 43, 44 và ngân sách 204.800 token mỗi seed. Chỉ số chính là trung bình và độ lệch chuẩn mẫu của bits/byte trên validation. Xem [báo cáo ba seed](reports/phase1_study.md) và [số liệu tổng hợp](runs/phase1-study/summary.json).

Để kiểm tra lại trên môi trường tham chiếu, chạy từ thư mục gốc. Lệnh tổng hợp nạp lại ba checkpoint, chấm validation và kiểm tra các số đo đã lưu. Các lệnh này không huấn luyện thêm.

```powershell
python -m gpt_baseline prepare
python summarize_phase1.py runs/phase1-study
```

Để lặp lại hai seed bổ sung, chọn thư mục mới. Lệnh đầu chạy tuần tự hai lượt huấn luyện và hai phiên benchmark. Lệnh sau ghép hai lượt này với mốc seed 42 gốc. Công cụ yêu cầu môi trường đo giống bản tham chiếu, bao gồm phiên bản phần mềm, hệ điều hành và thông tin bộ xử lý được ghi trong metrics.

```powershell
python run_phase1_study.py --output runs/study-repeat-01
python summarize_phase1.py runs/study-repeat-01
```

## Dùng checkpoint có sẵn

Chạy từ thư mục gốc trong PowerShell. Môi trường đã kiểm tra dùng Python 3.12.10, torch 2.10.0+cpu và psutil 7.2.2. Nếu cần cài thư viện cho môi trường mới, dùng `python -m pip install -r requirements.txt`. Chỉ torch và psutil được dùng trực tiếp ngoài thư viện chuẩn.

```powershell
$env:PYTHONUTF8 = "1"
python -m unittest discover -s tests -v
python verify_reference.py
python -m gpt_baseline generate runs/phase1-seed42/model.pt --prompt "ROMEO:" --count 128 --temperature 0.8
```

Sinh văn bản, kiểm thử và kiểm tra checkpoint hoạt động ngoại tuyến. Mỗi token biểu diễn một byte. Mô hình có thể sinh chuỗi UTF-8 không hợp lệ, khi đó CLI hiển thị ký tự thay thế. Đặt `--temperature 0` để chọn greedy.

## Tái lập phép đo

```powershell
python -m gpt_baseline prepare
python -m gpt_baseline evaluate runs/phase1-seed42/model.pt
python -m gpt_baseline train --config configs/phase1.json --output runs/reproduction-01
python verify_reference.py --replay runs/reproduction-01
python -m gpt_baseline benchmark runs/reproduction-01/model.pt --output runs/reproduction-01/benchmark.json
```

Lệnh `prepare` tải [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) khi thiếu và luôn kiểm tra SHA-256. Máy ngoại tuyến có thể dùng bản sao nguyên byte tại `data/tinyshakespeare.txt`. Lệnh `evaluate` chỉ chấm validation.

Mỗi lần train cần một thư mục mới. Benchmark cần đường dẫn tệp mới trong thư mục đã tồn tại. Đổi tên `reproduction-01` khi lặp lại. Giữ nguyên `gpt_baseline/`, `configs/phase1.json` và `runs/phase1-seed42/` để bảo toàn mốc đối chứng. Tạo cấu hình riêng cho thí nghiệm khác. Lệnh kiểm tra đối chiếu mã nguồn, cấu hình, checkpoint, số liệu và tệp benchmark gốc. Tùy chọn `--replay` yêu cầu trọng số và chỉ số validation trùng chính xác. Khác phiên bản PyTorch hoặc phần cứng có thể gây sai lệch số học.

Checkpoint lưu trọng số và metadata phục vụ đánh giá và sinh văn bản. Quy trình tái lập huấn luyện bắt đầu từ seed ban đầu. Không có chức năng tiếp tục từ trạng thái optimizer.
