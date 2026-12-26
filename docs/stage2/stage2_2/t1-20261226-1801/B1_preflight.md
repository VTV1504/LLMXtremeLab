# II.2 · B1 · PASS

2026-12-26T18:11:07+07:00 → 2026-12-26T18:11:22+07:00 · 14.75 s. T1 đã dùng 14.77 s, còn 2085.23 s.

## Mục tiêu, đầu vào, tiêu chí, lệnh dự kiến và rủi ro

Mục tiêu hiệu chỉnh tài nguyên bằng fixture tổng hợp. Đầu vào lock T1 và snapshot. Lệnh dự kiến python -m t1.run --worker B1. Yêu cầu đủ thời gian và tài nguyên, đúng hash và số mốc theo protocol, không mất hữu hạn. Rủi ro gồm chậm CPU, lỗi ghi đĩa, sai stream. Dừng an toàn nếu thiếu ngân sách.


## Thực hiện và bằng chứng

- `python -u -m t1.run --worker B1` · exit 0 · [log](logs/B1_1.log)

Cập nhật [tiến độ](progress.md), báo cáo này và [manifest kèm SHA-256](experiment_manifest.json).

Đã tạo calibration.json và đồng hồ chung. PASS gate A, hash, tài nguyên, ghi thư mục độc quyền. Fixture tổng hợp riêng 3 warmup + 40 update gồm AdamW, mean 133.200 ms/bước, eval 512 nhãn 18.000 ms, bundle 0.161 s. Tài nguyên byte {'ram': 8557592576, 'disk': 93106049024, 'peak': 353615872}. Dự báo từ B1 29.22 phút so với 20,90–22,89 phút II.1. Giả định 126 batch đánh giá/mốc, dự phòng probe và overhead. Không tính là kết quả corpus. Chuyển seed 42.

**Gate B1 · PASS**
