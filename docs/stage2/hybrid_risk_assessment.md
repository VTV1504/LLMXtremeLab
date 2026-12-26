# 2-0b · Rủi ro và tiêu chí nghiệm thu

**Phạm vi.** Đây là danh sách kiểm thử đề xuất trước khi tiến hành [ma trận thí nghiệm](hybrid_experiment_matrix.md). Kết quả đã chạy chỉ có trong [nhật ký 2-0a](baseline_audit.md) và [probe 2-0b](recirculation_feasibility.md).

| Ưu tiên | Nguy cơ và hậu quả | Cách phát hiện và điều kiện dừng |
|---|---|---|
| Chặn | Đọc nhãn, tương lai hoặc dùng norm toàn chuỗi | Thay hậu tố, cắt prefix ở 1, 2, giữa, 127, 128. So mọi hidden, K/V hợp lệ và logits trước điểm đổi. Dừng nếu sai. Không truyền Y vào forward |
| Chặn | Nhầm thời gian với chiều sâu hoặc tiêm thẳng vào token mới | Xung feedback chỉ tại t. M2 giữ nguyên logits đến hết t, K/V phía trên d của t phải phản ánh cập nhật khi có t+1. Quan sát attention của t+1 trên mẫu dựng tay. M3-A có thể đổi logits ngay tại t. Không yêu cầu mọi tín hiệu đều làm đổi dự đoán |
| Chặn | K/V sai offset, nối hai bản cũ hoặc dùng nhầm cache giữa lượt | Thử q = 1 và q = 2 với key có giá trị phân biệt. So từng nhịp với tham chiếu không cache, kể cả biên prefill → decode. Kiểm số key bằng số vị trí hợp lệ, chiều thời gian và chỉ số lượt |
| Chặn | Trạng thái truyền giữa sample hoặc sau trượt context | So A riêng, A sau B, A cùng B, hoán vị batch, reset chọn lọc và thay padding. Sau byte 129 phải khớp tính lại 128 byte cuối từ vị trí 0. Không cập nhật state hàng đã kết thúc |
| Chặn | Sao chép block thay vì dùng chung, sai gradient | Đếm tham số duy nhất, object identity, data_ptr, số lần gọi và số lần xuất hiện trong optimizer. So gradient trước clip với tổng gradient của các bản sao cùng giá trị trong đồ thị trải phẳng. Kiểm cả kernel attention lẫn MLP |
| Chặn | Hỏng checksum, ghi đè, dùng nhầm format hoặc resume sai | Thư mục chạy mới. Thử tệp lỗi hash, receipt sai, sai config, sai next_step. So chạy liền và phục hồi trên fixture được duyệt, gồm RNG, offset, loss, optimizer và state sau bước kế. Không sửa snapshot |
| Cao | Gradient xuyên thời gian bị cắt hoặc norm tăng mất kiểm soát | Kiểm đường gradient từ loss ở token sau tới nguồn token trước với fixture có tín hiệu. Không detach state, tránh in-place. Log norm, cosine, tỷ lệ clip, NaN/Inf, norm bằng 0. Dừng ngay khi mất hữu hạn |
| Cao | Nhầm tác dụng do dropout, thay norm hay hiệu chỉnh phân phối | Chạy α = 0 với cùng lịch và RNG, đối chứng M6 cùng norm cập nhật, đối chứng song song đích, temperature trên development nếu duyệt. Đo cả BPB gốc ở temperature 1 và accuracy. Không chọn nhiệt độ trên test |
| Cao | Chọn cấu hình trên validation nhiều lần, đếm lặp seed | Lưu cả thất bại, chốt pilot, không tính replay, điểm LR dùng lại hay checkpoint sớm như seed mới. Tách họ cấu trúc, khóa confirmation. Không tuyên bố xác nhận độc lập từ validation Shakespeare |
| Cao | Gán lợi thế cho recursion khi mô hình được tính nhiều hơn | Báo số tham số, số lần gọi logic, FLOPs ước tính, thời gian, RAM, token, tốc độ và so M4. Hạch toán riêng phép tái tính. Không suy rộng latency máy tăng tốc sang CPU |
| Trung bình | Pilot quá chậm hoặc lưu trace quá mức | Đo prefix 8/32/128, batch 1 và 4 trước khi lập ngân sách. Theo dõi peak RAM cả tiến trình, dung lượng checkpoint và dự báo thời gian. Tắt trace đầy đủ mặc định, dừng khi vượt trần được duyệt |

## Quy tắc so sánh đề nghị

Cùng phép toán và RNG yêu cầu bằng tuyệt đối. Cho đường có thứ tự kernel khác, đề xuất FP32 eval với $|x-y|\le10^{-5}+10^{-5}|y|$ từng phần tử cho logits và hidden, ghi max sai số và vị trí. Chốt riêng ngưỡng gradient trước chạy. Đây là ngưỡng đề xuất, chưa xác nhận cho mọi chiều sâu. Nếu lệch, lưu mẫu lỗi tối thiểu, đối chiếu FP64 trên mẫu nhỏ và sửa nguyên nhân. Không tăng dung sai sau khi xem kết quả.

Chỉ xem xét mở rộng khi kiểm đúng hoàn tất và còn ngân sách. BPB thấp hơn nhưng thua M6 hoặc đối chứng biên độ chỉ hỗ trợ kết luận về can thiệp tổng thể. Nếu BPB tốt mà tracking không cải thiện, chỉ ghi nhận kết quả language modeling. Nếu kết quả đổi dấu theo seed, mốc hoặc ngân sách, giữ kết luận giới hạn đúng điều kiện đó.
