# PHASE I.5 — BASELINE CALIBRATION & RESEARCH READINESS

## 1. Bối cảnh

Giai đoạn I của dự án 1-Bit Recursive Reasoning LLM đã hoàn thành.

Theo báo cáo phase1_final.pdf, dự án đã xây dựng GPT decoder-only với các cấu hình 2, 4, 6 và 8 Transformer Block, hidden dimension 128, 4 attention heads, MLP dimension 512, Pre-LN, GELU, byte-level tokenizer và weight tying.

Mỗi cấu hình đã được huấn luyện với ba random seed 42, 43, 44, ngân sách 400 bước và 204.800 byte-token trên Tiny Shakespeare.

GPT 2 block đạt validation bits/byte trung bình thấp nhất, nhưng learning curves cho thấy khoảng cách giữa các mô hình đang thu hẹp khi ngân sách huấn luyện tăng.

Trước khi triển khai Recursive Transformer và Hybrid Recursive Feedback Transformer, cần thực hiện một milestone chuyển tiếp để hiệu chỉnh baseline và chuẩn hóa điều kiện nghiên cứu.

## 2. Nguyên tắc bắt buộc

- Không ghi đè mã nguồn, checkpoint hoặc kết quả Giai đoạn I.
- Giữ nguyên GPT 6 block làm Historical Baseline.
- Bổ sung GPT 2 block làm Lightweight Baseline.
- Không sử dụng tập test để lựa chọn hyperparameter.
- Không tự ý triển khai Recursive Transformer, Recirculation hoặc Hybrid Transformer.
- Không tạo kết quả thực nghiệm giả.
- Báo cáo bằng tiếng Việt.

## 3. Nhiệm vụ A — Independent Baseline Audit

Khảo sát repository và kiểm tra:

- Model architecture.
- Parameter counting.
- Tokenizer.
- Dataset splitting.
- Window sampling.
- Causal masking.
- Weight tying.
- Training loop.
- Optimizer configuration.
- Learning-rate scheduling.
- Weight initialization.
- Gradient clipping.
- Random seed management.
- Checkpoint compatibility.
- Evaluation protocol.
- Reproducibility.

Kiểm tra lại công thức số tham số dự kiến:

P(n) = 49.408 + 197.120 × n

Trong đó n là số Transformer Block độc lập.

Xác minh công thức bằng mã nguồn và parameter counting thực tế.

Xuất danh sách 20 kiểm thử đã thực hiện trong Giai đoạn I, mô tả mục đích và kết quả của từng kiểm thử.

Kiểm tra xem việc đối chiếu cùng seed giữa các độ sâu có thực sự sử dụng cùng chuỗi dữ liệu huấn luyện hay không.

## 4. Nhiệm vụ B — Training Budget Scaling

Mở rộng thí nghiệm với bốn cấu hình:

- GPT-2.
- GPT-4.
- GPT-6.
- GPT-8.

Giữ nguyên tokenizer, dataset split, batch size, sequence length, model dimensions và các điều kiện thí nghiệm không liên quan.

Sử dụng ba random seed 42, 43, 44.

Ngân sách huấn luyện tối đa ban đầu là 4.000 bước.

Ghi nhận checkpoint và kết quả tại các mốc:

- 0 bước.
- 100 bước.
- 200 bước.
- 300 bước.
- 400 bước.
- 1.000 bước.
- 2.000 bước.
- 4.000 bước.

Nếu training schedule phụ thuộc tổng số bước, phải phân biệt rõ việc tiếp tục checkpoint cũ với việc huấn luyện lại theo schedule mới.

Không được coi hai protocol này là tương đương nếu chưa kiểm chứng.

Trước khi chạy, báo cáo thời gian và tài nguyên dự kiến. Chờ phê duyệt nếu vượt ngân sách được người nghiên cứu chấp thuận.

## 5. Nhiệm vụ C — Learning Rate Sensitivity

Đề xuất pilot cho GPT-2 và GPT-6 với các learning rate:

- 0,0003.
- 0,001.
- 0,003.

Ngân sách ban đầu: 1.000 bước, seed 42.

Giữ nguyên các điều kiện khác.

Phân tích liệu kết quả giữa các độ sâu có phụ thuộc đáng kể vào learning rate hay không.

Chỉ mở rộng sang nhiều seed sau khi có kết quả pilot và được phê duyệt.

## 6. Nhiệm vụ D — Training Diagnostics

Bổ sung hoặc xác minh khả năng ghi nhận:

- Training cross-entropy.
- Validation cross-entropy.
- Bits/byte.
- Byte-level perplexity.
- Gradient norm.
- Activation norm theo layer.
- Learning rate.
- Parameter count.
- Training tokens.
- Estimated FLOPs.
- Wall-clock training time.
- CPU time.
- Peak training memory.
- Peak inference memory.
- Forward latency.
- Generation throughput.

Phân biệt rõ số liệu đo trực tiếp và số liệu ước tính.

Không thay đổi hành vi mô hình khi diagnostics bị tắt.

## 7. Nhiệm vụ E — Phân tích kết quả

Xây dựng:

- Learning curves theo training steps.
- Learning curves theo training tokens.
- Learning curves theo wall-clock time.
- Learning curves theo estimated FLOPs.
- Parameter–performance curves.
- Paired seed comparisons.
- Accuracy hoặc loss–compute Pareto frontier.

Phân tích:

1. GPT 2 block có tiếp tục dẫn đầu khi tăng ngân sách huấn luyện không?
2. Các mô hình sâu hơn có thu hẹp khoảng cách không?
3. Kết quả có nhạy với learning rate không?
4. Có bằng chứng về undertraining hoặc optimization instability không?
5. Có thể xác định cấu hình baseline phù hợp hơn cho Giai đoạn II không?

Không kết luận mô hình đã hội tụ chỉ vì loss giảm chậm tại một vài mốc.

Không khẳng định ý nghĩa thống kê nếu chưa có đủ bằng chứng.

## 8. Nhiệm vụ F — Chuẩn bị Giai đoạn II

Chỉ thực hiện khảo sát và thiết kế, chưa hiện thực hóa kiến trúc mới.

Đánh giá khả năng hỗ trợ:

- Shared Transformer Block.
- Fixed-depth recursion.
- Intermediate hidden states.
- Per-token activation feedback.
- Depth-wise feedback.
- Temporal Recirculation.
- Causal prefix invariance tests.
- KV-cache compatibility.
- Parameter-matched comparison.
- Compute-matched comparison.
- State Tracking Benchmark.
- Multi-step Reasoning Benchmark.

Đề xuất các interface tối thiểu để triển khai Recursive GPT và Hybrid Recursive Feedback Transformer.

Không tự ý bổ sung Adaptive Halting, Hierarchical Reasoning hoặc Quantization.

## 9. Sản phẩm đầu ra

Tạo hoặc đề xuất các tài liệu:

- docs/phase1_5/baseline_audit.md
- docs/phase1_5/test_inventory.md
- docs/phase1_5/training_budget_scaling.md
- docs/phase1_5/learning_rate_sensitivity.md
- docs/phase1_5/compute_analysis.md
- docs/phase1_5/stage2_readiness.md
- docs/phase1_5/experiment_manifest.json

Lưu kết quả thực nghiệm và cấu hình ở thư mục riêng, không ghi đè Giai đoạn I.

## 10. Quy trình thực hiện

Trước tiên chỉ thực hiện Nhiệm vụ A và lập kế hoạch chi tiết cho các nhiệm vụ B đến F.

Báo cáo:

- Những nội dung đã xác minh.
- Những lỗi đã phát hiện.
- Những thông tin còn thiếu.
- Các quyết định cần người nghiên cứu phê duyệt.
- Thời gian và tài nguyên dự kiến.
- Danh sách file dự kiến chỉnh sửa.
- Các rủi ro ảnh hưởng đến tính hợp lệ của nghiên cứu.

Dừng lại sau bước audit và lập kế hoạch, chờ phê duyệt trước khi chạy các thí nghiệm mới.