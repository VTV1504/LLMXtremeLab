# II.2 · A5 · PASS

2026-12-26T18:08:40+07:00 → 2026-12-26T18:10:59+07:00 · 139.062 s. Ngoài đồng hồ huấn luyện T1.

## Mục tiêu, đầu vào, tiêu chí, lệnh dự kiến và rủi ro

Khóa CLI và kiểm ngân sách, regression toàn bộ bằng python -m unittest discover -s tests -v rồi python -m t1.audit verify. Đầu vào gồm source, lock, snapshot và thư mục mới. Rủi ro nhầm output, giờ máy, đổi hash hoặc đếm test trùng. GO khi tất cả test chặn PASS, đủ RAM/disk, không lệch hash.


## Thực hiện và bằng chứng

- `python -m unittest discover -s tests -v` · exit 0 · [log](logs/A5_1.log)
- `python -m t1.audit verify` · exit 0 · [log](logs/A5_2.log)

Cập nhật [tiến độ](progress.md), báo cáo này và [manifest kèm SHA-256](experiment_manifest.json).

Đã thêm t1/run.py và tests/test_t1_gate.py. Discovery duy nhất 46/46 PASS, 0 FAIL, 0 SKIP, 14,389 s. Bao gồm 28 test cũ, 8 test II.1 và 10 test T1. Không cộng các lần kiểm tra riêng trước đó. Danh sách nằm trong log 1. Test kiểm CLI từ chối path trùng, cấu hình sai, thiếu RAM/disk và trần giờ, gradient probe không đổi optimizer/RNG, resume và overfit. Log 2 xác nhận 628 hash và RAM/disk còn 8,46/86,74 GiB. Đã kiểm lại validate qua stdin và output chưa có. Chỉ fixture tổng hợp, chưa đánh giá corpus mới. Không có blocker. Tự chuyển B1 theo quyền II.2.

**Gate A5 · GO**
