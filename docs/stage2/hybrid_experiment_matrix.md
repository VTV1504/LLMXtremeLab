# 2-0b · Ma trận thí nghiệm chờ duyệt

**Mục tiêu.** Tách tác dụng của chia sẻ trọng số, số lần tính, feedback cùng vị trí và feedback qua thời gian. Mọi con số ngân sách dưới đây là đề xuất hoặc phép tính từ cấu hình. Chưa chạy bất kỳ ô mới nào.

## 1. Lý do và tiêu chí chính

Ở [I.5, mục 4–7](../../reports/phase1_5/final.md), GPT 8 dẫn đầu ở 1.000 và 2.000 bước, GPT 2 dẫn ở 400 và 4.000. Tại 1.000 bước GPT 6 hơn GPT 2 khoảng 0,0517 BPB. Ở cùng khoảng 4,33 TFLOP, GPT 2 học 2.867 bước và hơn GPT 6 khoảng 0,4795 BPB. Vì vậy cần báo hai kết luận riêng ngay cả khi dấu khác nhau.

**Đề nghị chọn trước** Δ validation BPB của M1 toàn lõi trừ GPT 2 ở 4.000 bước làm chỉ số chính cho hiệu quả theo tham số và token. Chỉ số hiệu quả theo chi phí riêng là M1 tại 1.000 bước trừ GPT 2 tại 2.867 bước. Báo đồng thời Δ với GPT 6 cùng bước. Δ âm có lợi. Không chọn bước đẹp nhất. Giữ lại seed riêng, hiệu ghép cặp, trung bình, SD mẫu và số seed cùng dấu. Ba seed chỉ cho tín hiệu thăm dò. Không coi từng byte hay từng checkpoint là seed độc lập.

## 2. Các đợt độc lập

| Đợt | Phép so sánh | Khóa trước khi chạy | Điều kiện chuyển tiếp |
|---|---|---|---|
| F0 · Kiểm đúng | M0 với đường mới ở R = 1, K = 0 và lịch đủ α = 0 | T nhỏ, FP32 eval, prefix, sample, mask, cache và trace | Qua [các phép kiểm](hybrid_risk_assessment.md) |
| F1 · Inference đóng băng | GPT 6 B bước 4.000 làm M0, M2, M5 cùng checkpoint. Đo thêm M1 lặp hai block trên GPT 2 đã học nếu được duyệt | Checksum, eval, tắt gradient, không cập nhật optimizer, không thêm BOS. Đo BPB, PPL và độ trễ | Chỉ diễn giải khả năng can thiệp sau train |
| T1 · Train có kiểm soát | M1 toàn lõi 2 × 3 từ đầu, đối chiếu GPT 2, 6 đã xác minh | Seed 42, 43, 44. LR 0,001. Mốc 0/100/200/300/400/1.000/1.300/2.000/4.000 | Chỉ mở rộng nếu đúng giao thức, không lỗi số và trong trần được duyệt |
| T2 · Tương tác | Hai bảng nhân tố bên dưới, mỗi nhánh train từ đầu hoặc cùng nhánh frozen riêng | p = 2, c = 2, d = 2, j = 2, nguồn cuối, β = 1, α cố định | Đủ bốn ô ghép cặp mới báo tương tác |
| S · Nhiệm vụ có đáp án | So tập con đã khóa trên benchmark tổng hợp riêng | Duyệt bộ sinh, giao thức học nhiệm vụ và ngân sách độc lập | Đánh giá xác nhận một lần sau khóa |

F1 và T1 độc lập. F1 thất bại không bác bỏ khả năng học khi huấn luyện từ đầu. Trong F1, nếu cần so M3 với M1 có Prelude, ánh xạ cố định GPT 4 sang P₁,P₂,C₁,C₂ và tái dùng hai block cuối. Ghi rõ đây là can thiệp inference trên trọng số học ở R = 1. Không gộp với T2.

### Pilot tuần tự thay cho tích Descartes

1. F1 seed 42, d = 2, s = 4, K = 1. Thử α thuộc {0, 0,025, 0,05, 0,075, 0,10, 0,15, 0,20}. K = 0 làm mốc riêng. Đo chi phí trước trên prefix ngắn, chỉ dùng **đủ 55.769 nhãn** để báo BPB validation chuẩn. Dừng nếu vượt trần, giữ cả điểm xấu.
2. Khóa một α dựa trên BPB phát triển thấp nhất, hòa chọn α nhỏ. Nếu α = 0 đứng đầu thì báo kết quả âm và không mở rộng tìm kiếm tự động. Tại α đã khóa, so s = 6 với 4 ở d = 2 và thử d = 1 ở s đã khóa. Tối đa 10 cấu hình M0/M2 trên seed 42 gồm cả mốc. Dùng M5 cùng cặp và mức α đã khóa làm đối chứng bổ sung. Đánh giá cặp đã chốt trên seed 43 và 44. Các seed này dùng cùng validation đã xem, chỉ kiểm độ ổn định theo trọng số.
3. Với hybrid, khảo sát lần lượt R ∈ {1,2,3,4} ở p = 2, c = 2, K = 0. Giữ R = 2 làm cặp chính cùng GPT 6. Sau đó đối chiếu K ∈ {0,1}, bắt đầu α = 0,05 và α = 0 trên cùng lịch. Chỉ thay một yếu tố mỗi lượt. Thử j = 1 hoặc 2 ở lượt cuối, rồi j = 2 lượt áp chót nếu R ≥ 2. Thử đích P₁, P₂. Nếu có ngân sách riêng, p = 3 thêm P₃ và đối chứng tương ứng. Không đưa α tối ưu F1 vào T2 sau khi xem điểm T2.

### Ghép ngân sách và chi phí

- **Parameter-matched.** M1 toàn lõi và GPT 2 có 443.648 tham số. M1 có Prelude, M3 và M6 cùng 837.888 với GPT 4. Không thêm tham số khi đổi K, α, s hoặc d.
- **Token-matched.** T1/T2 dùng cùng hash offset, X và Y ở từng seed và mốc, batch 4 × 128. 400, 1.000, 2.000, 4.000 bước tương ứng 204.800, 512.000, 1.024.000 và 2.048.000 nhãn. Giữ AdamW, clip, split và đánh giá gốc. Nếu hash hay giao thức lệch, tách kết quả cũ khỏi so sánh ghép cặp.
- **Compute-matched.** M1 toàn lõi và M4 GPT 6 cùng số lượt dense. Đối chiếu thêm M1 ở 400/1.000/1.300 với GPT 2 tại 1.147/2.867/3.727 theo [bảng điểm đo trực tiếp](../../reports/phase1_5/means.csv). Với kiến trúc khác, chọn số bước nguyên gần nhất theo dự toán chi phí mỗi bước, lưu độ lệch và đo trực tiếp. Dùng GPT 10 cho A nếu cần khớp 10 lượt. B phải tính cả replay, số key thực, backward và chi phí cache. Báo FLOPs mô hình hóa, thời gian thực và RAM tách riêng. Không nội suy thành kết quả đo.
- **Trần đề nghị cho T1.** Ba lượt mới × 4.000 bước, 6.144.000 nhãn, khoảng 51,94 TFLOP train. Ngoại suy từ 414,97 giây/lượt GPT 6 cho ra khoảng 20,75 phút vòng train trên máy cũ. Cần dự phòng đánh giá, I/O và chênh lệch kernel. Đề nghị giới hạn 35 phút riêng T1, kiểm dung lượng trước khi ghi, dừng an toàn khi chạm trần. F1 có prefill tuần tự nên đo thử rồi trình dự toán riêng. Chưa có ngân sách T2 hoặc S.
- Giữ σ projection theo n vật lý ở T1 để đối chiếu khởi tạo GPT 2. σ theo L hiệu dụng là ablation riêng. Khi train temporal cần BPTT trong cửa sổ, không tự detach. Tỷ lệ clipping cuối kỳ GPT 2 từng đạt 100%, nên log norm trước clip, tỷ lệ clip, thay đổi trọng số và thời gian mỗi mốc. Không điều chỉnh LR hoặc clip sau khi xem kết quả chính.

## 3. Phân tích tương tác

Khóa n = 4, cùng 2 Prelude và 2 Core. Biến a = 0/1 ứng với R = 1/2. Biến b = 0/1 là tắt/bật tín hiệu. Chạy hai bảng riêng cho A và B, cùng seed, mốc, α và vị trí tương đối. Với b = 0 đo thêm K = 1, α = 0 để tách chi phí lịch tính.

| a | b = 0 | b = 1 chiều sâu | b = 1 thời gian |
|---|---|---|---|
| 0 | M0 GPT 4 | M5 | M2 GPT 4 |
| 1 | M1 có Prelude | M3-A | M3-B |

Với Y là BPB mỗi seed, $I=(Y_{11}-Y_{10})-(Y_{01}-Y_{00})$. I âm nghĩa là feedback làm giảm BPB nhiều hơn khi có recursion. Với accuracy dùng 1 − accuracy để giữ cùng hướng. Báo cả bốn điểm, hai hiệu đơn, I từng seed và SD. M6 thay tín hiệu thật ở ô 11 để kiểm chứng hướng. Ghi cả đối chứng chỉ đổi biên độ. Với dữ liệu tổng hợp, lấy mẫu lại theo họ bài và giữ nguyên cặp giữa các mô hình nếu ước lượng bất định.

R tăng làm đổi chi phí và độ sâu. Do đó bảng này đo tác động của việc bật recursion ở cùng tham số. Muốn tách riêng tác dụng buộc trọng số, so bổ sung với GPT 6 độc lập có cùng lịch bật/tắt feedback. Báo tương tác theo ngân sách riêng. Không suy ra hiệp đồng khi M3 chỉ thắng M0 hoặc khi thiếu ô.

## 4. Benchmark bổ sung, chưa tạo dữ liệu

| Nhóm | Đầu vào và đáp án kiểm được | Nhiễu và thước đo |
|---|---|---|
| State Tracking | Gán, đổi và truy vấn thanh ghi. Ví dụ `A=1 B=2 SWAP A B ?A` cho 2 | Cặp cùng độ dài byte khác số thao tác hữu ích. Exact match, lỗi theo số cập nhật, so với đoán giá trị gán cuối |
| Multi-step Reasoning | Ánh xạ không chu kỳ trên đường truy vấn. `a>b b>c c>d a+3?` cho d | Đảo thứ tự cạnh, đổi tên, thêm nhánh nhiễu. Exact match và NLL đáp án theo số hop |
| Contextual Understanding | Hai ngữ cảnh gán nghĩa khác nhau cho cùng ký hiệu, cùng câu hỏi cuối. Ví dụ `K=red J=blue ?K` và hoán đổi hai màu | Cân bằng nhãn, khoảng cách và nhiễu. Tỷ lệ đúng cả cặp phản thực cùng mức đổi log-odds. Chỉ đo ràng buộc ngữ cảnh ký hiệu |
| OOD Generalization | Học độ khó 1–3, xác nhận cùng miền trên cấu trúc mới, ngoại suy 4–6. Tách thêm hoán vị tên hoặc mẫu lệnh mới | Tách từng trục dịch chuyển. Báo accuracy từng mức, chênh ID−OOD và đường suy giảm, kiểm soát độ dài byte |

Dùng byte gốc, tổng đề và đáp án ≤ 128, không thay Tiny Shakespeare. Bộ thực thi xác định sinh đáp án, kiểm bằng ví dụ tay. Chuẩn hóa cấu trúc sau đổi tên để chia theo họ trước khi sinh biến thể, giữ cặp phản thực cùng split, khử trùng đề và cấu trúc. Khóa seed sinh, tỷ lệ, số mẫu mỗi ô, định dạng và giải mã greedy trước khi chạy. Đề nghị train riêng trên chuỗi nhiệm vụ với loss đáp án, cùng số nhãn đáp án và báo cả số byte đã xử lý. Development để chọn, confirmation chưa xem để đánh giá, test khóa chờ duyệt. Không kỳ vọng GPT byte chỉ học Shakespeare tự hiểu cú pháp. Zero-shot nếu có chỉ là chẩn đoán. Không diễn giải điểm gần ngẫu nhiên như bằng chứng bác bỏ kiến trúc.
