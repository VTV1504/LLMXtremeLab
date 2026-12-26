# II.1 · Ma trận đối chứng T1

**Tất cả ô M1 dưới đây chưa chạy.** GPT 2 và 6 là số block trong dự án. [Điểm lịch sử trực tiếp](../../reports/phase1_5/means.csv) · [Protocol](experiment_protocol.md) · [Ma trận Hybrid gốc](hybrid_experiment_matrix.md).

| Vai trò | M1 bước | GPT đối chứng và bước | Đại lượng giữ cố định | BPB đối chứng I.5 |
|---|---:|---|---|---:|
| Chính | 4.000 | GPT 2 tại 4.000 | 443.648 tham số, 2.048.000 nhãn | 2,7600 |
| M4 cùng chiều sâu hiệu dụng | 4.000 | GPT 6 tại 4.000 | 6 lượt block, 2.048.000 nhãn | 2,8427 |
| Compute chính | 1.000 | GPT 2 tại 2.867 | ≈ 4,329 TFLOP, lệch +0,0116% | 2,8975 |
| Compute phụ sớm | 400 | GPT 2 tại 1.147 | ≈ 1,731 TFLOP, lệch +0,0291% | 3,3453 |
| Compute phụ muộn | 1.300 | GPT 2 tại 3.727 | ≈ 5,627 TFLOP, lệch +0,0089% | 2,7809 |

Tính hiệu với bản ghi từng seed, không trừ từ trung bình làm tròn. Dùng GPT 6 hiện có làm M4, không tính lại như seed mới. Chi phí tương đương theo FLOPs matmul ước tính. Ở cùng token, khởi tạo residual của GPT 6 dựa trên 6 block, khác M1. Không quy mọi khác biệt cho riêng weight tying. Nếu thiếu điểm trực tiếp hoặc hash không khớp thì ghi chưa so được. Không nội suy. Không so GPT 2 tại 1.300 như mốc đã đo.

## Các nhánh giữ lại cho milestone riêng

F1 inference đóng băng độc lập T1. T2 giữ hai bảng 2×2 trên bốn block vật lý gồm hai Prelude và hai Core. Trục recursion R = 1/2 và feedback tắt/bật. Dùng M0, M1 có Prelude, M5, M3-A cho depth-wise và thay M5/M3-A bằng M2/M3-B cho temporal. Kiểm α = 0 cùng lịch, hướng ngẫu nhiên M6, chỉ đổi norm và M4 khớp compute. Tính tương tác $(Y_{11}-Y_{10})-(Y_{01}-Y_{00})$ theo seed. Chưa có dữ liệu để kết luận synergy.

S dành cho state tracking, multi-step reasoning, contextual binding và OOD. Cần duyệt bộ sinh, chống trùng cấu trúc và khóa tập xác nhận trước. Không sinh dữ liệu trong II.1.
