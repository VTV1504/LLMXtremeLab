# PHASE I.5 — APPROVAL & EXECUTION

## 1. Phê duyệt kết quả audit

Đã xem xét và chấp thuận bảy tài liệu Phase I.5.

Công nhận nhiệm vụ A — Independent Baseline Audit đã hoàn thành.

Phê duyệt triển khai các nhiệm vụ B, C, D, E và F theo kế hoạch đã đề xuất, với các điều chỉnh dưới đây.

Giữ nguyên GPT-6 làm Historical Baseline và GPT-2 làm Lightweight Baseline.

## 2. Bảo toàn Giai đoạn I

- Không ghi đè mã nguồn, cấu hình, checkpoint, báo cáo hoặc kết quả Giai đoạn I.
- Lưu snapshot và checksum trước khi triển khai.
- Đề xuất khởi tạo Git local, thiết lập .gitignore và tạo mốc phase1-frozen.
- Không tự động push repository lên dịch vụ bên ngoài.
- Quản lý checkpoint và dữ liệu lớn bên ngoài lịch sử Git.
- Không sử dụng tập test cuối để lựa chọn hyperparameter hoặc kiến trúc.

## 3. Phê duyệt ngân sách

- Nhiệm vụ B: 12 lượt, 4.000 bước mỗi lượt.
- Nhiệm vụ C: ưu tiên tái sử dụng hai ô LR 0,001 của B nếu đã xác minh tương đương.
- Tối đa 18 lượt huấn luyện nghiên cứu mới cho B và C.
- Tối đa 27.648.000 byte-token cho các lượt nghiên cứu B và C.
- CPU FP32, 4 luồng PyTorch.
- Chạy tuần tự, không chạy nhiều mô hình song song.
- Dự phòng tối thiểu 2 GiB RAM trống và 3 GiB dung lượng đĩa.
- Trần thời gian thực cho các lượt nghiên cứu, đánh giá và phân tích: 180 phút, không tính thời gian phát triển mã.
- Nếu dự báo vượt ngân sách, dừng an toàn và báo cáo trước khi tiếp tục.

Không tự động tăng số seed hoặc ngân sách huấn luyện ngoài phạm vi được duyệt.

## 4. Kiểm thử trước khi thực thi

Hiện thực hóa checkpoint đầy đủ theo kế hoạch.

Bắt buộc kiểm tra:

- Khôi phục model state.
- Khôi phục AdamW state.
- Khôi phục RNG và sampler state.
- Tương đương giữa huấn luyện liên tục và huấn luyện gián đoạn.
- Tính bất biến khi bật/tắt diagnostics.
- Không ghi đè kết quả.
- Phát hiện checksum hoặc metadata không hợp lệ.
- Khả năng tái hiện checkpoint bước 400 của Giai đoạn I.

Nếu không tái hiện được checkpoint tham chiếu, lưu bằng chứng và điều tra trước khi tiếp tục.

Không tự ý nới dung sai hoặc thay đổi protocol.

## 5. Điều chỉnh nhiệm vụ B

Giữ nguyên ma trận:

- Depth: 2, 4, 6, 8.
- Seed: 42, 43, 44.
- LR: 0,001.
- Training steps: 4.000.

Giữ nguyên tám mốc checkpoint chính đã đề xuất.

Bổ sung một số mốc validation compute-matched trực tiếp, tính từ quy ước FLOPs đã xây dựng.

Sử dụng các ngân sách FLOPs tham chiếu tương ứng GPT-6 tại bước 400 và 1.000, đồng thời đề xuất thêm mốc chung nếu phù hợp.

Chọn số bước nguyên gần nhất cho từng độ sâu và báo cáo sai lệch FLOPs.

Không cần tạo thêm checkpoint đầy đủ tại các mốc compute-matched nếu không cần thiết. Phải lưu kết quả đánh giá, số bước, số token và FLOPs thực tế theo quy ước.

Không sử dụng nội suy loss làm bằng chứng chính cho so sánh compute-matched.

## 6. Điều chỉnh nhiệm vụ C

Giữ nguyên pilot LR:

- 0,0003.
- 0,001.
- 0,003.

Ưu tiên hoàn thành GPT-2 và GPT-6 với seed 42 trong nhiệm vụ B trước khi mở rộng các lượt còn lại.

Sử dụng kết quả tại bước 1.000 để đối chiếu pilot.

Không thay đổi LR của ma trận B dựa trên kết quả C.

Không mở rộng sang seed mới nếu chưa được phê duyệt riêng.

## 7. Điều chỉnh nhiệm vụ D

Ngoài các diagnostics đã đề xuất, bổ sung nếu chi phí hợp lý:

- Gradient norm theo từng Transformer Block.
- Residual update ratio.
- Cosine similarity giữa hidden state đầu vào và đầu ra của block.
- Relative hidden-state change.

Chỉ đo activation diagnostics trên probe cố định tại các mốc đã định.

Không giữ computation graph không cần thiết.

Phân biệt chỉ số đo trực tiếp, chỉ số tính từ dữ liệu đo và chỉ số ước lượng.

Giữ nguyên quy ước FLOPs giữa tất cả mô hình.

Không sử dụng diagnostics như một cơ chế điều chỉnh training hoặc adaptive halting.

## 8. Nhiệm vụ E — Phân tích

Thực hiện đầy đủ kế hoạch phân tích đã đề xuất.

Bổ sung:

- Token-matched comparison.
- Compute-matched comparison tại các mốc thực đo.
- Parameter–performance frontier.
- Wall-time–performance frontier.
- Phân tích gradient và residual theo độ sâu.
- Phân tích độ nhạy LR.
- Đánh giá liệu ngân sách 4.000 bước đã đủ để xác định xu hướng hay chưa.

Không khẳng định hội tụ chỉ dựa trên loss giảm chậm.

Không coi nhiều checkpoint của cùng seed là nhiều quan sát độc lập.

Nếu cần thêm thí nghiệm để xác nhận, chỉ lập đề xuất và chờ phê duyệt.

## 9. Nhiệm vụ F — Thiết kế Giai đoạn II

Chỉ thiết kế trên giấy, chưa triển khai kiến trúc mới.

Đặc tả riêng:

1. Recursive Transformer.
2. Depth-wise Activation Feedback.
3. Temporal Recirculation.
4. Hybrid Recursive Feedback Transformer.

Bổ sung phân tích:

- Physical depth và effective computational depth.
- Initialization theo physical depth và effective depth.
- Gradient accumulation qua shared block.
- Causal prefix invariance.
- State isolation và reset.
- Feedback ablation.
- Zero-feedback equivalence.
- Compute-matched và parameter-matched controls.
- Reasoning dataset có độ phức tạp kiểm soát.
- Development validation, confirmation validation và locked test.

Không đồng nhất activation feedback trong forward pass với gradient backpropagation.

Không triển khai Adaptive Halting, Hierarchical Reasoning hoặc Quantization.

## 10. Báo cáo cuối Phase I.5

Xuất báo cáo tổng hợp bằng tiếng Việt, bao gồm:

- Kết quả thực nghiệm thực tế.
- Learning curves.
- Kết quả theo từng seed.
- Paired differences.
- Compute-matched results.
- LR sensitivity.
- Diagnostics.
- Chi phí tính toán và bộ nhớ.
- Kết quả kiểm thử.
- Các lượt thất bại hoặc bị gián đoạn.
- Giới hạn thực nghiệm.
- Những quyết định cần phê duyệt trước Giai đoạn II.

Cập nhật experiment manifest theo trạng thái thực tế.

Không tạo số liệu giả, không che giấu lượt thất bại, không thay đổi tiêu chí đánh giá sau khi thấy kết quả.

Kết thúc Phase I.5, dừng lại và chờ người nghiên cứu đánh giá trước khi triển khai Giai đoạn II.