# II.1 · Giao thức đề xuất cho T1

**Chưa chạy.** Cần PI duyệt [đề xuất II.2](stage2_2_training_proposal.md). [Thiết kế](stage2_design.md) · [Đối chứng](experiment_matrix.md) · [Căn cứ I.5](../../reports/phase1_5/final.md).

## Giả thuyết và chỉ số

M1 có thể giảm BPB so với GPT 2 ở cùng số tham số và số nhãn khi dùng lại Core ba lần. Hiệu ứng có thể mất đi khi giữ cùng chi phí. Định nghĩa Δ = BPB M1 − BPB đối chứng, âm có lợi. Chỉ số chính tại bước 4.000 so GPT 2. Báo riêng hiệu với GPT 6 cùng bước và ngân sách tương đương GPT 6 bước 1.000.

**Đề nghị PI cân nhắc** mức giảm tối thiểu 0,02 BPB cho tiêu chí thực tiễn chính, tương đương PPL giảm khoảng 1,38% trên cùng phân phối, vì $1-2^{-0,02}\approx 0,0138$. Đây là mốc diễn giải chi phí tăng 2,87 lần, không phải ngưỡng thống kê hay quyết định đã khóa. Đề nghị báo số seed cải thiện và nêu bất đồng dấu kể cả khi đạt mốc trung bình. Không suy ra lợi thế compute từ tiêu chí chính. Nếu đổi ngưỡng phải chốt trước T1.

## Điều kiện cố định nếu được duyệt

- Chạy mới từ đầu theo thứ tự seed 42, 43, 44. p = q = 0, c = 2, R = 3. M1 giữ σ theo P. CPU FP32 deterministic bốn luồng. Không kế thừa optimizer từ checkpoint GPT.
- Tiny Shakespeare raw byte, vocab 256, split liên tiếp 90/5/5, không BOS. Lấy bốn cửa sổ 129 byte có hoàn lại sau chia tập, nhãn dịch một byte. 512 nhãn/bước. Generator CPU riêng cùng seed. Không dùng test để chọn mô hình.
- AdamW β₁ = 0,9, β₂ = 0,95, LR cố định 0,001, decay 0,1 cho tensor từ hai chiều và 0 cho vector. Một lần zero_grad → CE trung bình → backward → đo gradient → clip L2 toàn cục 1,0 → step. Không chia gradient cho R. Ghi loss, norm trước clip từng block và tổng, tỷ lệ vượt ngưỡng, norm thay đổi trọng số, tính hữu hạn, thời gian và RAM. Không đổi LR hay clip sau khi quan sát.
- Bước 0, 100, 200, 300, 400, 1.000, 1.300, 2.000, 4.000. Mỗi seed có 2.048.000 nhãn. Đánh giá qua evaluate ở eval mode, reset từng cửa sổ, đúng 55.769 nhãn validation kể cả 89 cuối. Probe train 8.192 nhãn báo riêng. Chốt bước cuối ngay từ đầu. Không dùng checkpoint tốt nhất.
- Hash SHA-256 cộng dồn song song riêng cho starts, X và Y, int64 little-endian theo thứ tự batch như [engine](../../phase1_5/engine.py). Đối chiếu tại mọi mốc tương ứng. Khi so khác số bước, kiểm mỗi nhánh với hash ở chính bước đó.
- Tính CE, PPL = exp(CE) và BPB = CE/ln(2) mỗi seed trước khi tổng hợp, báo Δ từng seed, mean, SD mẫu, số seed cùng dấu, đường học, FLOPs ước tính và wall-clock. Không gộp điểm đo hay replay thành seed. Chỉ ba seed thăm dò.

## Đã kiểm tra trước T1

Tái tạo sampler chỉ dùng 1.003.854 byte train, 4.000 lần lấy mẫu mỗi seed, không forward. Đối chiếu ba hash tại 8 mốc chung của GPT 2 và 6, thêm mốc 1.300 của GPT 6 và 1.147/2.867/3.727 của GPT 2. Đúng 20 bản ghi mỗi seed, **60/60** tổng cộng. Mỗi bản ghi lịch sử khai báo 55.769 nhãn validation. [Kết quả](stage2_1_test_results.json) lưu hash cuối. Phải kiểm lại stream thực mà adapter M1 sử dụng trong T1. Chưa có phép đo BPB M1.
