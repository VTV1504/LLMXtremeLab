# II.1 · Tiêu chí khóa trước khi viết mã và chạy fixture

**Phạm vi.** CPU FP32 deterministic tối đa 4 luồng, tổng thời gian kiểm thử ≤ 900 giây. Seed khởi tạo 42, input byte tổng hợp công thức xác định, không BOS. Không optimizer step. Dừng khi phát hiện lệch manifest baseline, rò rỉ hoặc vượt trần.

| Kiểm tra chặn | Fixture và điều kiện đạt |
|---|---|
| Bảo toàn | Kiểm SHA-256 baseline_manifest, corpus dạng hash, index 136 checkpoint và manifest I.5 trước và sau. Kiểm ZIP và từng thành viên. Báo riêng sai khác prompt hiện hành so với snapshot lịch sử, không sửa snapshot |
| Tương đương | GPT 2 block I.5 B seed 42 bước 4.000 qua checked, nạp strict cả GPT và M1 R = 1. So từng đầu ra block, logits, CE, greedy qua biên context, evaluate trên tensor tổng hợp nhỏ |
| Hợp đồng | R = 1…4 đều có 443.648 tham số, 20 tensor duy nhất, kiểm cả đăng ký trùng, data_ptr, identity, số lần gọi, tied head qua gradient token vắng mặt và nhóm AdamW. Từ chối R sai, shape sai, T = 0 và 129, nhãn truyền vào forward |
| Nhân quả | R = 3, T = 128, B = 2. Prefix 1, 2, 64, 127, 128 và thay toàn hậu tố khi còn byte. So mọi đầu ra block và logits. Đảo batch, thay hàng khác, chạy riêng và lặp sau mẫu khác. Eval xác định |
| Chia sẻ | R = 1…4, eval có autograd, byte tổng hợp [2,16], θ khởi tạo mới. So logits, CE và gradient trước clip với GPT 2R block có từng bản sao cùng giá trị. Tổng gradient từng block gồm norm, attention và MLP. Ngoài core so trực tiếp |
| Quan sát | R = 3 ở train mode có dropout, cùng RNG. Bật/tắt observer phải khớp logits, gradient, RNG sau phép tính và số tham số. Kiểm tháo hook kể cả lỗi, xử lý cosine khi zero norm và phát hiện nonfinite |
| Khởi tạo | So P và L ở R = 3, seed 42, cùng input và mẫu Gaussian. Xác minh chỉ projection thay đổi, đo activation, gradient và alignment. Không dùng chất lượng để chọn |
| Tài nguyên | Đo forward, backward và eval với batch 4 × 128 tổng hợp. Báo thời gian, RAM và ngoại suy riêng, không cập nhật trọng số |

**Dung sai cố định.** Cùng phép toán và RNG yêu cầu đúng tuyệt đối, kể cả thay hậu tố cùng kích thước. Khi kích thước hoặc kernel đổi, kiểm từng phần tử với |x−y| ≤ 1e−5 + 1e−5 |y|. Gradient shared so tổng bản sao có thể đổi thứ tự cộng FP32 qua tối đa bốn lượt. Khóa atol = 1e−6 và rtol = 1e−5 cho phép cộng khác thứ tự, chặt hơn ngưỡng forward ở vùng gần 0. Gradient ngoài core và cùng thứ tự yêu cầu exact. Ghi max tuyệt đối và tương đối theo mẫu số max(|y|, 1e−12), chỉ số và tên tensor. Nếu sai, điều tra fixture nhỏ, không nới ngưỡng. Cosine khi một trong hai norm bằng 0 ghi null. Alignment dùng ε = 1e−12.

**Không áp dụng** cache, temporal, feedback, resume và các nhánh chưa triển khai. GO chỉ là đề nghị PI duyệt giai đoạn sau khi đủ kiểm tra chặn và dự toán, không cấp quyền chạy.
