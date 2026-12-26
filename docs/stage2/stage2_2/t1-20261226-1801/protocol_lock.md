# Khóa T1 trước quan sát kết quả

SHA-256 [JSON](protocol_lock.json) `68185df1547e2c27b9a43f6f4feb57cafcb3d8d6265e8519f8ce4ad695ef8d39`. Seed 42,43,44 chạy nối tiếp từ đầu. M1 p=0 c=2 q=0 R=3, σ=0,01, CPU 4 luồng FP32. AdamW (0,9 và 0,95), LR 0,001 cố định, decay ma trận 0,1, dropout 0,1, clip 1. Mỗi seed 4.000 bước × 512 nhãn. Mốc 0/100/200/300/400/1.000/1.300/2.000/4.000 theo lịch chính thức II.1, thay mốc 3.000 minh họa.

Δ = BPB đối chứng trừ M1, dương có lợi theo II.2, đảo dấu so với đề xuất II.1. Primary ghép GPT 2 ở bước 4.000. Mean Δ ≥ 0,02 BPB là ngưỡng thực tiễn, không phải kiểm định thống kê. Báo từng seed, mean, SD mẫu, min/max. Tính PPL mỗi seed. Secondary GPT 6 cùng nhãn. GPT 2 cùng FLOPs tại endpoint cần 11.466,67 bước, chỉ có checkpoint đến 4.000. Ba cặp đo phụ trong JSON dùng point hiện hữu và báo rõ thiếu trọng số. Không nội suy hoặc chọn mốc theo kết quả.

Giữ byte, split và evaluate I.5 với 55.769 nhãn, không chạm test. Trạng thái và BPB trung gian đo 512 nhãn validation đầu ở 0/400/2.000/4.000, gradient ở 0/4.000. Mean theo vị trí, ε=1e−12. Mặc định tắt quan sát trong train. Tổng 2.100 giây từ B1 gồm overhead, dự phòng 120 giây. Dừng nếu không đủ tài nguyên, sai integrity, leakage, nonfinite hay sai giao thức. Kết quả xấu không phải tiêu chí dừng.
