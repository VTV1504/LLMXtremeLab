# C · Đề xuất pilot độ nhạy learning rate

**Chờ duyệt. Chưa chạy pilot và chưa có kết luận về độ nhạy LR.** Giai đoạn I chỉ đo LR 0,001. Đổi độ sâu trong dữ liệu cũ không cho biết hiệu ứng của LR.

## Ma trận

| Block | Seed | LR cố định | Số bước mỗi ô | Số token mỗi ô |
|---:|---:|---|---:|---:|
| 2 | 42 | 0,0003 · 0,001 · 0,003 | 1.000 | 512.000 |
| 6 | 42 | 0,0003 · 0,001 · 0,003 | 1.000 | 512.000 |

Giữ toàn bộ [giao thức B](training_budget_scaling.md) ngoài LR và độ dài lượt. Với cùng độ sâu và seed, dùng cùng trọng số ban đầu, cùng thứ tự batch và luồng dropout khởi đầu. Khởi tạo mới optimizer mỗi ô. Với độ sâu khác nhau chỉ yêu cầu khớp chuỗi dữ liệu. Không lựa chọn dựa trên test. Lưu tại bước 0, 100, 200, 300, 400, 1.000. Mỗi ô bắt đầu từ bước 0, không đổi LR giữa chừng. Theo dõi loss mỗi 100 bước và diagnostic giống B.

## Hai phương án chi phí

| Phương án | Số lượt mới | Token mới | Checkpoint mới | Train và đánh giá ước tính | Dự phòng gồm ghi tệp và đo cuối |
|---|---:|---:|---:|---:|---:|
| Pilot độc lập | 6 | 3.072.000 | 36 | 7,34 phút | 10–15 phút |
| Dùng lại hai ô LR 0,001 của B nếu đủ điều kiện | 4 | 2.048.000 | 24 | 4,89 phút | 7–10 phút |

Ước theo thời gian train trung bình 400 bước của mỗi độ sâu nhân 2,5 và chi phí năm lần đánh giá cũ nhân 6/5. Dự trù 1 GiB đĩa cho C, dùng chung mức RAM dự phòng 2 GiB khi chạy tuần tự. Trọng số và hai moment khoảng 345 MiB cho 36 checkpoint. Dự toán B + C độc lập là **90–115 phút, 27.648.000 token**. Không cộng đúp các lượt dùng lại.

Đề xuất dùng lại hai ô nếu B được duyệt và đã hoàn thành, chỉ sau đối chiếu hash mã, môi trường, trạng thái ban đầu, LR cố định, generator, chuỗi nhãn, mốc và giao thức đánh giá tới bước 1.000. Ghi nguồn checkpoint và digest thay vì sao chép. Nếu có lịch phụ thuộc số bước hoặc điều kiện lệch, không dùng thay thế. Chuyển sang phương án độc lập cần có ngân sách tương ứng đã duyệt.

## Cách trả lời câu hỏi nghiên cứu

- Chỉ số chính là validation bits/byte bước 1.000. Ghi thêm loss, perplexity, train probe, chênh lệch validation–train probe, gradient trước clip, tỷ lệ clip, activation norm và thời gian. Không dùng điểm tốt nhất giữa đường làm kết quả chính.
- Với mỗi độ sâu n, tính hiệu b(n, LR) − b(n, 0,001). Với từng LR, tính Δ(LR) = b(6, LR) − b(2, LR). Δ dương nghiêng về 2 block. Đối chiếu thêm Δ(LR) − Δ(0,001) để mô tả tương tác giữa LR và độ sâu.
- Báo cáo cả sáu ô, kể cả lượt lỗi. Đánh dấu đảo hạng, mức biến động theo LR, gradient không hữu hạn, clipping kéo dài và dao động loss. Đối chiếu với biến thiên seed của B tại 1.000 bước nếu có, không dùng SD đó làm ngưỡng kiểm định. Một seed chỉ cho tín hiệu mô tả. Không tuyên bố ý nghĩa thống kê, không thay LR tham chiếu.
- Nếu thấy đảo hạng hoặc dấu hiệu bất ổn, lập đề xuất kiểm tra lại. **Chỉ mở rộng nhiều seed sau khi người nghiên cứu xem kết quả pilot và phê duyệt riêng.**

Dự kiến sau duyệt dùng `configs/phase1_5/lr_pilot.json`, trình train và bộ đo chung của B/D, `tests/phase1_5/test_pilot.py`, `runs/phase1_5/C/<run_id>/` và `reports/phase1_5/lr_pilot.md`. Chưa tạo các tệp này.
