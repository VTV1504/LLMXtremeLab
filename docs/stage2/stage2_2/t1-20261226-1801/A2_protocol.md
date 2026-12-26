# II.2 · A2 · PASS

2026-12-26T18:03:25+07:00 → 2026-12-26T18:04:56+07:00 · 91.203 s. Ngoài đồng hồ huấn luyện T1.

## Mục tiêu, đầu vào, tiêu chí, lệnh dự kiến và rủi ro

Khóa giao thức T1 theo prompt hiện hành và II.1. Đọc config I.5, point và receipt. Dùng python -m t1.protocol để kiểm SHA, lịch, chi phí và mốc so sánh. Điều kiện đạt gồm đủ đối chứng primary từng seed, tách mốc phụ và giữ nguyên quy tắc. Rủi ro đảo dấu Δ và nhầm mốc 1.300 với 3.000.


## Thực hiện và bằng chứng

- `python -m t1.protocol` · exit 0 · [log](logs/A2_1.log)

Cập nhật [tiến độ](progress.md), báo cáo này và [manifest kèm SHA-256](experiment_manifest.json).

Đã tạo t1/protocol.py và [khóa trước train](protocol_lock.md) cùng JSON và protocol.sha256. PASS kiểm cấu hình và 60 point lịch sử, 48 checkpoint tương ứng. Mốc GPT 2 gần nhất với 11.466,67 là 4.000, hụt 65,12% FLOPs. Đối chứng phụ 1.147/2.867/3.727 chỉ có metric. Không giả định thời gian bằng nhau.

Adapter sẽ giữ evaluate và data, dùng P đếm tham số, L tính matmul. Tách vòng cập nhật khỏi Trainer I.5 vì class đó tự tạo GPT độc lập. Không thay LR, schedule, optimizer hoặc split. Chỉ đọc tệp và hash trên CPU. Tiếp theo A3.

**Gate A2 · PASS**
