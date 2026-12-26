# D–E · Kế hoạch chẩn đoán huấn luyện và phân tích chi phí

**Chưa triển khai.** Nguồn kiểm tra hiện trạng gồm [run_scaling.py](../../run_scaling.py), [benchmark.py](../../gpt_baseline/benchmark.py) và [dữ liệu gốc](../../runs/phase1-scaling/). Không ngoại suy điểm đo mới từ các đường học cũ.

## D. Từ điển phép đo đề xuất

Mỗi dòng ghi ID giao thức, độ sâu, seed, LR, bước, token và hash cấu hình. Ghi rõ giá trị quan sát trực tiếp, giá trị tính lại từ số đo và đại lượng ước lượng. Bước 0 dùng null cho chỉ số chưa có, không điền 0 cho loss hoặc gradient chưa quan sát.

| Chỉ số | Hiện trạng I | Cách thu thập đề xuất |
|---|---|---|
| Training cross-entropy | Có mean theo 100 batch và mẫu cố định | Ghi loss nat/byte từng bước trước update với dropout, trung bình 100 bước và mỗi đoạn. Mẫu train 8.192 nhãn đầu ở eval tách cột. |
| Validation cross-entropy | Có | Tại từng mốc, ghi tổng NLL và 55.769 nhãn. Chia tổng cho số nhãn, không trung bình các batch theo trọng số bằng nhau. |
| Bits/byte và perplexity theo byte | Có | Tính từ loss từng seed bằng L / ln(2) và exp(L) trước khi tổng hợp. Lưu cả giá trị gốc. |
| Gradient norm | Clip có sẵn, chưa lưu | Lấy giá trị trả về từ chính lệnh clip_grad_norm_ sau backward. Ghi L2 trước clip từng bước, tỷ lệ vượt 1, median, P95, max trong mỗi đoạn. Không clip lần hai. |
| Activation norm từng layer | Chưa có | Tại mốc, hook chỉ đọc trên đầu ra sau residual cuối từng block, eval trên 4 cửa sổ đầu cố định của train probe. Ghi trung bình và max L2 của 512 vector 128 chiều. Tách theo layer. Không giữ đồ thị gradient, không dùng dữ liệu test. |
| LR, số tham số, token | LR cấu hình, số tham số và token có sẵn | Đọc LR từng nhóm ngay trước optimizer step, đếm tham số duy nhất bằng numel, cộng số nhãn thực đã dùng cho update. Không tính probe hay validation vào token train. |
| FLOPs | Chưa có | Dùng công thức ước lượng dưới đây, kèm phiên bản quy ước. Không ghi nhãn là số đo phần cứng. |
| Wall time và CPU time | Chỉ có tổng | Đo bằng perf_counter và process_time, giây tích lũy mỗi mốc, tách train, eval, checkpoint I/O và tổng end-to-end. CPU gồm các luồng trong tiến trình và có thể lớn hơn wall time. |
| Peak memory khi train | Chưa có | Một tiến trình mới mỗi lượt. Trên Windows ghi peak_wset theo byte sau từng mốc, đỉnh tích lũy của tiến trình gồm cả model, optimizer, eval và runtime. Nếu cần đỉnh riêng vòng train, lấy mẫu RSS trong vòng train, ghi chu kỳ và xem như cận dưới. |
| Peak memory khi suy luận | Có trên Windows | Tiến trình mới chỉ nạp checkpoint và benchmark, ghi peak_wset và RSS cuối bằng MiB. Nếu thiếu bộ đếm, ghi null hoặc mức lấy mẫu kèm phương pháp, không so lẫn. |
| Forward latency | Có | Batch 1, prompt byte 0–127, eval, inference_mode. Bỏ 10 lượt khởi động, đo 100 lượt, báo median và P95 theo thứ hạng gần trên. |
| Generation throughput | Có | Greedy 32 byte tiếp nối prompt trên, không KV cache. Khởi động 2, đo 20. Lấy tổng byte mới chia thời gian thực của 20 lượt. Lưu mẫu thô. |

Đề xuất chỉ benchmark suy luận checkpoint cuối mỗi lượt. Các mốc khác vẫn lưu đủ checkpoint để đo sau khi duyệt. Chi phí inference được tách riêng khỏi training. Không dùng proxy CPU time để suy ra joule.

### Quy ước FLOPs dự kiến

Với chiều ẩn d = 128, context T = 128, vocab V = 256, n block thực thi mỗi token và N nhãn đã train, quy ước một multiply-add bằng hai FLOPs. Một block có 4d² phép nhân-tích lũy cho attention projections, 8d² cho MLP và khoảng 2Td cho hai tích ma trận attention tính trên hình vuông đầy đủ. Head dự đoán vẫn cần dV mỗi token dù dùng chung trọng số.

- Forward xấp xỉ `2 × N × [n × (12d² + 2Td) + dV]`.
- Forward + backward xấp xỉ ba lần forward. Số FLOPs train tích lũy dự kiến là `6 × N × [n × (12d² + 2Td) + dV]`.
- Kết quả theo quy ước trên cho 2, 4, 6, 8 block lần lượt là 2.949.120, 5.701.632, 8.454.144, 11.206.656 FLOPs train mỗi token. Đây là **ước tính**. Không tính LayerNorm, activation, softmax, optimizer, ghi tệp, probe và validation. Kernel causal có thể bỏ qua phần tam giác trên. Không trộn các cách đếm giữa mô hình.
- Khi so sánh mô hình dùng lại trọng số trong tương lai, n là số lần thực thi, phần thêm phải được tính riêng. Không lấy số tham số duy nhất thay số lần tính.

### Bảo toàn hành vi và kiểm thử dự kiến

Không đưa thay đổi vào package gốc. Khi tắt diagnostics, không đăng ký hook, không lấy thêm mẫu hoặc thay đổi RNG. Khi bật, dùng tensor detach và giảm chiều ngay, gỡ hook trong finally, khôi phục mode, không sửa tensor đầu ra. Không đồng bộ hoặc in log trong từng phép đo latency. Thời gian train có thể tăng do ghi log, phải báo riêng.

Trước khi chạy B, sau duyệt, kiểm tra trên tensor giả ba nhánh gốc, tắt và bật. So khớp chuỗi batch, LR, gradient, trọng số cuối và trạng thái RNG. Kiểm tra công thức FLOPs, số nhãn, độ dài log, thiếu trường bộ nhớ, phục hồi checkpoint, NaN/Inf và chặn ghi đè. Sau đó mới đối chiếu bước 400 thật với Giai đoạn I.

## E. Kế hoạch phân tích đã định trước

1. Kiểm tra đủ 4 × 3 × 8 = 96 điểm B và 2 × 3 × 6 = 36 điểm C nếu được duyệt. Tách rõ dữ liệu tham chiếu lại. Từ chối trộn protocol hoặc hash sampler lệch. Nếu thiếu một seed, báo thiếu và không trình bày như đủ n = 3.
2. Xuất bốn nhóm đường học theo bước, số token, wall time train tích lũy thực và FLOPs ước tính. Trục tung chính là validation bits/byte. Thêm CE của train, train probe, validation và perplexity. Vẽ từng seed, mean ± SD mẫu ở cùng mốc. Với trục wall time, hiển thị điểm thời gian thực từng lượt, ghi rõ nếu dùng tọa độ trung bình tại mốc. Không gán thời gian tuyến tính cho mốc cũ.
3. Vẽ số tham số so với bits/byte ở từng ngân sách chung, chỉ dùng số tham số học được duy nhất. So sánh cặp cùng seed với 2 và 6 block, ghi rõ chiều hiệu, cả ba hiệu riêng, mean và SD mẫu. Không coi tám mốc của một seed là tám bản lặp.
4. Vẽ Pareto theo hai trục chi phí riêng, FLOPs ước tính hoặc wall time train và loss validation. Chỉ so điểm thực đo ở bước dương trong cùng giao thức. Điểm bị loại nếu tồn tại điểm khác có cả hai đại lượng không lớn hơn và ít nhất một nhỏ hơn. Báo riêng frontier trung bình theo seed và độ nhạy theo từng seed. Tách B và C. Không gọi cùng số token là cùng compute. Nếu chưa có điểm đồng chi phí, báo rõ và không suy ra ưu thế tại ngân sách chưa đo.

| Câu hỏi | Bằng chứng cần dùng |
|---|---|
| 2 block còn dẫn đầu? | Xếp hạng trung bình bước 4.000, cả ba hiệu ghép cặp, số seed cùng chiều, diễn biến từ 400 đến 4.000. |
| Khoảng cách có thu hẹp? | Đo hiệu của từng độ sâu trừ 2 block theo mốc, xét cả độ lớn và đổi dấu. Không ép đơn điệu. |
| Phụ thuộc LR? | [Pilot C](learning_rate_sensitivity.md), mô tả mức đổi hiệu giữa các LR và đảo hạng, một seed không cho kết luận thống kê. |
| Undertraining hoặc mất ổn định? | So mức giảm loss trong nhiều đoạn theo token, train–validation gap, norm, tỷ lệ clip, đột biến và giá trị không hữu hạn. Không kết luận hội tụ chỉ từ đoạn giảm chậm. |
| Dùng mốc nào cho II? | Giữ hai mốc đã đặt tên. Chỉ đề xuất mốc bổ sung nếu tái lập, có lợi ở ngân sách mục tiêu và không bị chi phối theo tiêu chí đã chọn. Không tự thay mốc hoặc dùng test để quyết định. |

**Tệp tương lai sau duyệt.** `phase1_5/diagnostics.py`, `phase1_5/analyze.py`, `tests/phase1_5/test_diagnostics.py`, `tests/phase1_5/test_analysis.py`, `reports/phase1_5/curves.csv`, `paired.csv`, `pareto.csv`, biểu đồ và báo cáo trong cùng thư mục. D được tích hợp vào dự toán B/C. Dự phòng thêm 5–15 phút CPU theo thời gian thực cho kiểm tra lại và xuất báo cáo E trên máy hiện tại, chưa gồm thời gian viết mã. Cần duyệt quy ước FLOPs và tần suất đo trước khi thực thi.
