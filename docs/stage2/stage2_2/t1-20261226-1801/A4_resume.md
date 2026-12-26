# II.2 · A4 · PASS

2026-12-26T18:06:38+07:00 → 2026-12-26T18:08:40+07:00 · 121.203 s. Ngoài đồng hồ huấn luyện T1.

## Mục tiêu, đầu vào, tiêu chí, lệnh dự kiến và rủi ro

Thiết kế bundle độc quyền từ trạng thái adapter, metadata, optimizer và RNG. Chạy python -m unittest -v tests.test_t1_checkpoint. So chính xác chạy liền và resume khi có dropout. Thử lỗi metadata, hỏng nội dung, thiếu receipt, đổi R, thứ tự optimizer và gián đoạn công bố. Rủi ro ghi đè hoặc khôi phục sai stream.


## Thực hiện và bằng chứng

- `python -m unittest -v tests.test_t1_checkpoint` · exit 0 · [log](logs/A4_1.log)

Cập nhật [tiến độ](progress.md), báo cáo này và [manifest kèm SHA-256](experiment_manifest.json).

Đã tạo t1/checkpoint.py và tests/test_t1_checkpoint.py. Writer tạo mới thư mục, ghi .pending cùng ổ, fsync, hash, đọc kiểm, receipt rồi rename. Không khôi phục vào thư mục cũ. PASS 4/4, 8,026 s unittest CPU trên tensor tổng hợp. Dừng sau update 1 rồi chạy đến 4 khớp tuyệt đối loss, toàn bộ trọng số và AdamW, RNG, sampler, offsets, X/Y và next_step=5 với chạy liền. Đã từ chối hỏng byte, thiếu receipt, metadata giả, đổi R, sai optimizer/counter, offset, sai bước, trùng tên và gián đoạn. Không yêu cầu thời gian bằng nhau. Chưa thử resume corpus. Tiếp theo A5.

**Gate A4 · PASS**
