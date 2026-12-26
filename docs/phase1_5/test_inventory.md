# Danh mục 20 kiểm thử Giai đoạn I

Ngày 23/12/2026, chạy lại từ thư mục gốc bằng `python -m unittest discover -s tests -v` trên Python 3.12.10, torch 2.10.0+cpu. **20 đạt, 0 lỗi, 0 thất bại, 0 bỏ qua**, thời gian bộ kiểm thử báo 1,706 giây. Số dòng theo bản mã tại thời điểm audit.

## 11 kiểm thử trong [test_baseline.py](../../tests/test_baseline.py)

| STT | Dòng, lớp và phương thức | Mục đích và điều kiện kiểm tra | Kết quả |
|---:|---|---|---|
| 1 | 28 · `ModelTests.test_causal_prefix` | Thay hậu tố hoặc chỉ đưa prefix vào. Logits của bốn vị trí đầu khớp trong sai số cho phép. | Đạt |
| 2 | 34 · `ModelTests.test_independent_samples_and_calls` | Đối chiếu mẫu chạy riêng với mẫu trong batch, kể cả khi thay hàng còn lại và gọi lại. | Đạt |
| 3 | 41 · `ModelTests.test_independent_blocks_and_tied_classifier` | Hai block có địa chỉ tham số tách biệt. Byte 255 vắng ở đầu vào vẫn có gradient qua ma trận đầu ra dùng chung. Gradient hữu hạn. | Đạt |
| 4 | 51 · `ModelTests.test_locked_reference_size` | Khởi tạo cấu hình tham chiếu và đếm đủ 1.232.128 tham số. | Đạt |
| 5 | 56 · `ModelTests.test_invalid_settings` | Từ chối chiều không chia hết cho số head, chuỗi rỗng và chuỗi vượt context. | Đạt |
| 6 | 63 · `ModelTests.test_generation_slides_context` | Sinh greedy vượt context, kiểm tra kích thước, prefix, token đầu tiên và tính lặp lại. | Đạt |
| 7 | 72 · `DataTests.test_split_before_sampling` | Dữ liệu giả 200 byte chia đúng vị trí. Kiểm tra kích thước, nhãn dịch một bước và không vượt biên train. | Đạt |
| 8 | 81 · `DataTests.test_validation_targets_once` | Ghép các cửa sổ trên sáu độ dài, xác minh đúng thứ tự đầu vào và nhãn, kể cả phần dư. | Đạt |
| 9 | 88 · `DataTests.test_checksum_rejection` | Dữ liệu thay đổi phải bị từ chối khi xác thực SHA-256. | Đạt |
| 10 | 92 · `DataTests.test_validation_weighting_and_mode` | So với loss tính từng nhãn, kiểm tra 18 mục tiêu, liên hệ log(perplexity) và khôi phục chế độ train. | Đạt |
| 11 | 109 · `ExperimentTests.test_reproducibility_reload_and_no_overwrite` | Hai lượt rất nhỏ cùng seed, so từng tham số, nạp checkpoint, đếm 48 token và bảo vệ thư mục đã có. | Đạt |

## 5 kiểm thử trong [test_phase1_study.py](../../tests/test_phase1_study.py)

| STT | Dòng, lớp và phương thức | Mục đích và điều kiện kiểm tra | Kết quả |
|---:|---|---|---|
| 12 | 16 · `PhaseOneStudyTests.test_only_seed_changes` | Kiểm tra 42, 43, 44, cấu hình ngoài seed giữ nguyên và ngân sách 204.800 token. | Đạt |
| 13 | 23 · `PhaseOneStudyTests.test_rejects_replay_or_protocol_drift` | Từ chối thiếu hoặc trùng seed, sai giao thức, hash corpus hay ngân sách. | Đạt |
| 14 | 30 · `PhaseOneStudyTests.test_sample_standard_deviation_and_budget` | Xác minh trung bình, SD mẫu, cực trị, tổng token, thời gian, từ chối NaN và lượt sai. | Đạt |
| 15 | 46 · `PhaseOneStudyTests.test_audit_includes_targets_and_tail` | Kiểm tra phát hiện trùng cửa sổ gồm nhãn cuối và cửa sổ ngắn cuối cùng. | Đạt |
| 16 | 51 · `PhaseOneStudyTests.test_rejects_tampered_timings` | Kiểm tra mẫu thời gian, số lượt khởi động, median, P95 và thông lượng. | Đạt |

## 4 kiểm thử trong [test_scaling.py](../../tests/test_scaling.py)

| STT | Dòng, lớp và phương thức | Mục đích và điều kiện kiểm tra | Kết quả |
|---:|---|---|---|
| 17 | 22 · `ScalingTests.test_matched_grid` | Đủ lưới 4 độ sâu × 3 seed, chỉ hai trường này thay đổi và ngân sách giống nhau. | Đạt |
| 18 | 33 · `ScalingTests.test_monitoring_does_not_change_weights` | So trọng số và validation giữa hai vòng train trên mô hình nhỏ. Kiểm tra mốc, thiếu điểm và perplexity sai. | Đạt |
| 19 | 58 · `ScalingTests.test_matched_seeds_and_paired_differences` | Dùng dữ liệu giả kiểm tra ghép theo seed, chiều hiệu, SD, lượt trùng, lượt thiếu và hash nhãn lệch. | Đạt |
| 20 | 77 · `ScalingTests.test_artifacts_do_not_overwrite` | Kiểm tra CSV giống nhau được đối chiếu, CSV khác bị chặn và JSON chỉ được tạo mới. | Đạt |

**Giới hạn.** Hai kiểm thử 11 và 18 thực thi vài bước trên tensor giả trong bộ kiểm thử, không chạy nghiên cứu trên corpus. Kiểm thử 3 chỉ kiểm tra hai block của mô hình nhỏ. Kiểm thử 19 dùng dữ liệu giả. [Audit trên hiện vật thật](baseline_audit.md) bổ sung đếm tham số và tái tạo chuỗi nhãn. Chưa có kiểm thử phục hồi đầy đủ AdamW/RNG giữa chừng, đo ảnh hưởng của diagnostics đề xuất hay thử nghiệm kiến trúc mới. Các kiểm tra audit bổ sung không cộng vào tổng 20.
