# II.1 · Chi phí M1 và dự toán T1

[Phép đo độc lập](../../tests/stage2_1_resources.py) · [Mẫu thời gian thô](stage2_1_test_results.json) · [Nhật ký](stage2_1_implementation_report.md)

## Đã đo trên CPU, chưa train

Tiến trình mới FP32, 4 luồng intra-op, 1 inter-op, seed 42, R = 3. Batch tổng hợp 4 × 128, dropout bật khi đo forward + backward, evaluation tắt dropout. Ba warmup rồi 20 mẫu mỗi chế độ. Không tính zero_grad, kiểm hữu hạn, sampler, clipping hoặc optimizer vào thời gian forward + backward. Không có step. Evaluation gọi evaluate trên 513 byte tổng hợp. I/O ghi 6 MiB byte zero vào thư mục tạm trên cùng ổ, flush, fsync và đọc băm lại 5 lần, không lưu checkpoint.

| Công việc | Mean ms | Median ms | P95 ms |
|---|---:|---:|---:|
| Forward và CE | 50,98 | 50,74 | 56,74 |
| Backward | 24,02 | 25,10 | 27,31 |
| Cặp forward và backward | 75,00 | 73,86 | 82,49 |
| Eval 512 nhãn | 11,35 | 11,56 | 13,37 |
| I/O thô 6 MiB | 24,59 | 23,31 | 30,79 |

Peak working set trước probe I/O **330,65 MiB** gồm Python và PyTorch, chưa có AdamW. Tại phép đo còn 8,37 GiB RAM và 71,53 GiB disk. Đây là một phiên, phụ thuộc tải nền. P95 lấy theo thứ hạng làm tròn lên. Không cộng median riêng để thay median tổng.

## Ước tính mô hình

4 head, d = T = 128. Mỗi block mỗi token forward có 196.608 FLOP attention và 262.144 FLOP MLP, head chung thêm 65.536 FLOP. Dùng quy ước dense của I.5, bỏ qua norm, kích hoạt, dropout, optimizer và giảm tính toán do mask.

| R | Lượt block | FLOP forward/nhãn | FLOP train/nhãn | Dung lượng nếu lưu một hidden/lượt |
|---:|---:|---:|---:|---:|
| 1 | 2 | 983.040 | 2.949.120 | 0,50 MiB |
| 2 | 4 | 1.900.544 | 5.701.632 | 1,00 MiB |
| 3 | 6 | 2.818.048 | 8.454.144 | 1,50 MiB |
| 4 | 8 | 3.735.552 | 11.206.656 | 2,00 MiB |

Tại mọi R có 443.648 tham số. Trọng số FP32 1,69 MiB, gradient 1,69 MiB, hai moment AdamW 3,38 MiB. Tổng khoảng 6,77 MiB trước activation. Một hidden [4,128,128] chiếm 0,25 MiB, MLP mở rộng chiếm 1 MiB mỗi lượt. QKV và workspace phụ thuộc kernel. Bảng không phải dự toán toàn bộ activation hoặc RAM đỉnh. Cùng 6 lượt với GPT 6 có chi phí matmul tương đương.

## T1 đề xuất, chưa được phép chạy

12.000 bước, 6.144.000 nhãn, **51,942 TFLOP** cập nhật theo quy ước trên. Dự toán từ mean và kịch bản thay bằng P95 từng phép. Không diễn giải kịch bản P95 là phân vị thời gian cả thí nghiệm.

| Thành phần | Cách tính | Mean giây | Theo P95 giây |
|---|---|---:|---:|
| Forward + backward | 12.000 × thời gian batch | 900,01 | 989,83 |
| Dự phòng mỗi bước | 25% cho optimizer, sampler, diagnostics, hash và clip | 225,00 | 247,46 |
| Evaluation | 27 mốc × (109 batch đủ hoặc một phần + 1 tail + 16 probe) | 38,61 | 45,49 |
| Ghi và băm thô | 27 × probe 6 MiB | 0,66 | 0,83 |
| Dự phòng cố định | Khởi động, serialization, receipt, tổng hợp và dừng an toàn | 90,00 | 90,00 |
| **Tổng dự toán** | | **20,90 phút** | **22,89 phút** |

Dự phòng 25% và 90 giây là giả định cần duyệt. Ngoại suy cũ 20,75 phút chỉ tính vòng train GPT 6. Đề nghị giữ trần tổng 35 phút cho T1. Không gộp fixture II.1, F1 hay benchmark khác. Sau 100 bước đầu phải tính lại dự báo từ đồng hồ thực.

Checkpoint đầy đủ gồm khoảng 5,08 MiB trọng số và hai moment, thêm RNG, lịch sử và offset. Bản cũ 2 block bước 4.000 có 5.681.261 byte. Dự trù 8 MiB/bản × 27 = 216 MiB và một tệp tạm 8 MiB, phần còn lại cho log và báo cáo. Đề nghị tối thiểu 1 GiB disk trống và 2 GiB RAM khả dụng khi bắt đầu, chạy tuần tự. Theo dõi peak, tài nguyên trống và ETA mỗi mốc. Nếu còn dưới 60 giây hoặc dự báo vượt trần, dừng ở ranh giới batch, lưu phục hồi riêng nếu đủ tài nguyên, giữ checkpoint hợp lệ gần nhất. Không ghi đè, không tự nối lượt.
