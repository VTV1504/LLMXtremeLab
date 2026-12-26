# A4 · 2026-12-26T18:06:38+07:00
Thiết kế bundle độc quyền từ trạng thái adapter, metadata, optimizer và RNG. Chạy python -m unittest -v tests.test_t1_checkpoint. So chính xác chạy liền và resume khi có dropout. Thử lỗi metadata, hỏng nội dung, thiếu receipt, đổi R, thứ tự optimizer và gián đoạn công bố. Rủi ro ghi đè hoặc khôi phục sai stream.
