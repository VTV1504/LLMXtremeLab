# Independent Research Code Review

Trong nhiệm vụ này, hãy đóng vai trò một người phản biện kỹ thuật độc lập thay vì người trực tiếp phát triển kiến trúc.

Khảo sát các thay đổi mới nhất trong repository và đối chiếu với đặc tả nghiên cứu đã được phê duyệt.

Không mặc định rằng những thay đổi trước đó là chính xác.

## Nội dung kiểm tra

- Tính đúng đắn của mã nguồn.
- Tính đúng đắn của mô hình toán học.
- Actual weight sharing.
- Causal leakage.
- Data leakage.
- Hidden-state contamination.
- Gradient propagation.
- Parameter counting.
- Compute accounting.
- Checkpoint compatibility.
- Baseline regression.
- Reproducibility.
- Test coverage.
- Tính công bằng của các thí nghiệm đối chứng.
- Những kết luận khoa học chưa đủ bằng chứng.

Phân loại các vấn đề theo mức độ:

- Critical: Có thể làm sai kết quả nghiên cứu.
- High: Có thể ảnh hưởng đáng kể đến kết quả hoặc khả năng tái lập.
- Medium: Hạn chế kỹ thuật cần cải thiện.
- Low: Vấn đề nhỏ về chất lượng mã nguồn hoặc tài liệu.

Đối với mỗi vấn đề, cung cấp:

1. Vị trí file và dòng mã liên quan.
2. Mô tả vấn đề.
3. Bằng chứng.
4. Hậu quả tiềm tàng.
5. Phương án khắc phục.
6. Kiểm thử cần bổ sung.

Phân biệt lỗi đã được xác nhận với rủi ro mới chỉ được suy đoán.

Không tự ý sửa mã nguồn trong phiên review này.

Viết báo cáo bằng tiếng Việt và chờ phê duyệt trước khi tiến hành sửa lỗi.