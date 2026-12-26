# B · Kế hoạch tăng ngân sách huấn luyện

**Chờ duyệt, chưa chạy.** Mục tiêu là kiểm tra thứ hạng theo độ sâu và độ bền của chênh lệch so với hai mốc tham chiếu khi tăng ngân sách tới 4.000 bước. Không suy diễn kết quả sau bước 400 từ dữ liệu hiện tại.

## 1. Ma trận dự kiến

Giữ [cấu hình](../../configs/phase1.json), [giao thức](../../configs/phase1_study.json) và kiến trúc gốc. Bốn độ sâu độc lập 2, 4, 6, 8 × ba seed 42, 43, 44. Mỗi cặp chạy một quỹ đạo từ 0 tới 4.000. Trình tự theo seed lần lượt là 6–2–8–4, 4–8–2–6 và 2–6–4–8 như Giai đoạn I. Chạy tuần tự, CPU FP32 bốn luồng, deterministic. Không dừng sớm theo validation.

- Tiny Shakespeare nguyên byte, kiểm hash, tách 90/5/5 trước khi tạo cửa sổ. Không dùng test. Mỗi bước lấy 4 cửa sổ 129 byte có hoàn lại, context 128, dự đoán byte kế. Generator riêng theo seed.
- Chiều 128, 4 head, MLP 512, GELU, Pre-LN, tỷ lệ dropout 0,1, cùng quy tắc khởi tạo và weight tying. AdamW β = (0,9, 0,95), ε mặc định hiện hành 10⁻⁸, decay 0,1 cho ma trận, LR cố định 0,001, clip L2 ở 1,0.
- Chấm toàn bộ 55.769 nhãn validation và mẫu train cố định 8.192 nhãn với dropout tắt. Trung bình loss huấn luyện theo các nhóm 100 bước như trước. Lưu cả loss trung bình từ mốc trước để so sánh các đoạn dài. Bước 0 chưa có loss của batch, ghi null.

| Bước sau cập nhật | Token mỗi lượt | Hành động |
|---:|---:|---|
| 0 | 0 | Lưu khởi tạo, RNG trước lấy mẫu, chỉ số train cố định và validation |
| 100 | 51.200 | Lưu và đối chiếu điểm gốc |
| 200 | 102.400 | Lưu và đối chiếu điểm gốc |
| 300 | 153.600 | Lưu và đối chiếu điểm gốc |
| 400 | 204.800 | Lưu, kiểm hash nhãn và so từng tensor với checkpoint gốc đúng seed và độ sâu |
| 1.000 | 512.000 | Lưu và chấm, có thể dùng đối chiếu C nếu duyệt |
| 2.000 | 1.024.000 | Lưu và chấm |
| 4.000 | 2.048.000 | Lưu và chấm điểm cuối định trước |

Tổng tối đa **48.000 bước cập nhật, 24.576.000 token, 96 checkpoint**. Các mốc là ảnh chụp trên cùng quỹ đạo, không cộng ngân sách các mốc hay xem chúng là quan sát độc lập.

## 2. Khởi chạy và phục hồi

Đề xuất **huấn luyện lại từ đầu**. LR hiện tại không phụ thuộc độ dài lịch. Tuy nhiên checkpoint Giai đoạn I chỉ chứa trọng số và metadata. Nạp trọng số bước 400 với optimizer mới tạo một thí nghiệm khác. Không dùng cách đó để lấp đường học 4.000 bước. Mọi lịch phụ thuộc tổng số bước trong tương lai cần ID giao thức mới và phải tự chạy từ 0.

Định dạng I.5 dự kiến lưu trọng số, optimizer gồm moment và step, RNG PyTorch CPU, generator dữ liệu, seed, bước kế tiếp, thời gian tích lũy, checksum, cấu hình, trạng thái lịch nếu có và phiên bản mã. Hash chuỗi có thể tái tạo từ seed tới mốc đã lưu hoặc lưu digest theo từng đoạn với ranh giới xác định. Lưu ngoài đường dẫn cũ, ghi tệp mới, kiểm checksum sau ghi. Mọi lần phục hồi tạo thư mục con mới, liên kết digest cha. Chỉ tiếp tục checkpoint I.5 sau khi thử nghiệm nhỏ chứng minh bước kế tiếp, trọng số, trạng thái và nhãn bằng chạy liền. Không tính thời gian tạm ngắt.

## 3. Chi phí cho phương án đề xuất

Dùng [12 lượt cũ](../../runs/phase1-scaling/runs.csv), lấy tổng thời gian vòng train 400 bước × 10. Phần đánh giá ước bằng chênh lệch giữa thời gian có và không có đánh giá × 8/5. Dùng cùng máy i5-1135G7, không huấn luyện song song.

| Block | Train cũ trung bình mỗi seed, giây | Train mới cho ba seed, phút | Kể cả đánh giá, phút |
|---:|---:|---:|---:|
| 2 | 13,94 | 6,97 | 7,21 |
| 4 | 26,78 | 13,39 | 13,85 |
| 6 | 39,31 | 19,65 | 20,32 |
| 8 | 54,14 | 27,07 | 27,95 |
| Tổng | | **67,09** | **69,33** |

- Ước tính 261 phút CPU cộng dồn cho vòng train. Đề xuất dự trù **80–100 phút thực** cho B gồm ghi checkpoint, diagnostics và benchmark cuối 12 lượt. Khoảng dự phòng này là giả định vận hành, không phải số đo hay cam kết. Chưa gồm phát triển phần mềm, kiểm thử phục hồi hoặc đo suy luận ở mọi mốc.
- Trọng số và hai moment FP32 chiếm xấp xỉ 12 byte/tham số, nhân 24 checkpoint mỗi độ sâu, tổng xấp xỉ 1.137 MiB trước metadata. Bước 0 có thể chưa có moment. Đề nghị dành 2 GiB đĩa cho B, tối thiểu 2 GiB RAM trống để chạy một tiến trình. Đây là dung lượng dự phòng. Đỉnh RAM train chưa được đo. Đỉnh suy luận cũ tối đa 274,1 MiB, không dùng thay đỉnh train. Máy có khoảng 75,9 GiB đĩa và 6,6 GiB RAM trống lúc audit.
- Ước lượng lại sau kiểm thử ngắn **nếu đã được duyệt**. Nếu dự báo vượt trần được duyệt, dừng ở trạng thái an toàn và xin chỉ dẫn trước khi dùng thêm tài nguyên. Không ghi đè hoặc tự tăng ngân sách.

## 4. Kiểm soát và đầu ra sau duyệt

1. Chạy bộ kiểm thử cũ, xác minh tham chiếu, hash nguồn, cấu hình, dữ liệu. Thử bật/tắt diagnostics và phục hồi trên tensor giả. Không dùng ngân sách nghiên cứu trước khi duyệt.
2. Với mỗi lượt, kiểm điểm đầu, các điểm 100–400 và tensor bước 400 với Giai đoạn I. Yêu cầu khớp chính xác trên cùng môi trường. Nếu lệch, lưu bằng chứng và dừng lượt để điều tra. Không tự nới dung sai hoặc hợp nhất giao thức.
3. So hash vị trí, X và Y tích lũy tại từng mốc giữa độ sâu cùng seed. Nếu mất dữ liệu, NaN/Inf hoặc checksum sai, đánh dấu lỗi, báo cáo lượt thiếu. Chỉ tính thống kê ghép cặp khi đủ cặp.
4. Chấm lại checkpoint, xuất bảng và hình theo [kế hoạch D–E](compute_analysis.md). Mốc 4.000 là so sánh chính, các mốc trước mô tả quỹ đạo.

**Đường dẫn dự kiến, chưa tạo.** `configs/phase1_5/budget.json`, `phase1_5/train.py`, `phase1_5/checkpoint.py`, `tests/phase1_5/test_replay.py`, `runs/phase1_5/B/<run_id>/depth<n>-seed<s>/step-<k>/` và `reports/phase1_5/budget.md`. Dùng lại GPT và hàm dữ liệu hiện có, giữ nguyên gói đóng băng.

**Cần duyệt** 12 lượt chạy mới, số mốc, lưu đủ trạng thái, trần thời gian và bộ nhớ, đo suy luận ở bước cuối hay mọi mốc. Nếu chọn mọi mốc sẽ có 96 phiên thay vì 12, cần dự toán lại trước khi bắt đầu.
