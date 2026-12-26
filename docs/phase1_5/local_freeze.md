# Bảo toàn Giai đoạn I

Đã lưu [snapshot cục bộ](../../runs/phase1_5/phase1-frozen/snapshot.zip) trước khi triển khai, gồm 110 tệp, 71.679.988 byte. SHA-256 của ZIP là `c05d1c999c42f792464db008e9d74f82f6360d94e18f62e041e3ac3548048efd`. [Danh mục checksum](../../runs/phase1_5/phase1-frozen/checksums.json) bao gồm từng tệp. Loại trừ cache Python, môi trường ảo, thư mục Git và metadata công cụ trong .github. Bản manifest I.5 lúc chưa phê duyệt nằm trong snapshot. Chỉ manifest I.5 hiện hành được cập nhật trong nhóm tệp đã chụp.

## Đề xuất Git local, chưa thực thi

Thư mục dự án chưa có Git. Nếu được duyệt, dựng lịch sử từ snapshot trong thư mục tạm mới, không checkout đè thư mục làm việc. Kiểm tra hash từng tệp sau khi giải nén. Bổ sung các dòng sau **sau** các ngoại lệ đang có của .gitignore trong bản làm việc Git để chặn checkpoint Giai đoạn I, dữ liệu, snapshot và binary lớn.

```gitignore
*.pt
*.pth
*.ckpt
*.safetensors
*.zip
data/
runs/phase1_5/
.github/modernize/.runtime/
tmp/
```

Chỉ stage danh sách cho phép gồm nguồn, test, cấu hình, README, tài liệu và các bảng kết quả gọn. Rà soát git status và git diff --cached --stat để bảo đảm không lọt tệp lớn, khóa hoặc dữ liệu riêng. Tạo commit local với thông điệp `Freeze Phase I baselines and protocol`, gắn tag có chú thích `phase1-frozen` kèm hash ZIP. Sau đó mới ghi mã I.5 trong commit riêng. Không thêm remote, không push. Dữ liệu và checkpoint nằm ngoài lịch sử, phục hồi theo checksum. Snapshot cùng ổ đĩa chưa thay thế một bản sao lưu độc lập.
