# F · Đặc tả đề xuất Giai đoạn II

**Thiết kế trên giấy, ngày 24/12/2026.** Chưa hiện thực các mô hình hoặc tạo dữ liệu. Mọi thí nghiệm dưới đây cần phê duyệt mới. Các tên là ký hiệu toán học để so sánh cơ chế.

## 1. Hợp đồng chung

Đầu vào là ID byte [B,T], mặt nạ biên sample và cấu hình cố định. Embedding token cộng embedding vị trí tạo H⁰ [B,T,d] với d = 128. Dùng Pre-LN, causal SDPA, MLP GELU, cùng quy tắc dropout và head dùng chung token embedding như mốc gốc. Trả logits [B,T,256] sau LayerNorm cuối. Chỉ trả thêm trace theo yêu cầu. Không truyền nhãn vào phép tính logits. Ký hiệu Fⱼ là một block đầy đủ, đã gồm hai nhánh residual.

- **Physical depth p** là số block có bộ tham số độc lập. **Effective depth pR** là số lần thực thi block dọc đường từ embedding đến head của một token qua R lượt cố định. Nếu có trạng thái truyền qua thời gian, báo riêng chiều dài đường phụ thuộc theo thời gian, số lần đọc/ghi state và khả năng song song.
- Đề xuất ban đầu p = 2 và R = 3, không thêm embedding chỉ số lượt. Chỉ số lượt dùng để định vị trace và cache. Vị trí byte giữ nguyên khi đổi lượt. Khởi tạo state mới bằng 0 cho từng sample. Tách state của thuật toán khỏi K/V khi suy luận.
- Activation feedback là giá trị tính trong **forward**. Gradient truyền ngược là đạo hàm của loss theo tham số qua đồ thị đã mở ra. Không dùng gradient làm tín hiệu forward. Không tự detach activation khi train. Trace chỉ đọc bản tách đồ thị, không cập nhật state.

## 2. Bốn đặc tả tách biệt

### 2.1 Recursive Transformer

Đặt Hʳ,⁰ = Hʳ⁻¹,ᵖ với H⁰,ᵖ = H⁰. Mỗi lượt r = 1…R tính Hʳ,ʲ = Fⱼ(Hʳ,ʲ⁻¹) cho j = 1…p. Head chỉ đọc Hᴿ,ᵖ. Vòng lặp phải gọi đúng p đối tượng gốc. Không cộng lại toàn đầu vào sau mỗi lượt vì block đã có residual. Không thêm nhánh feedback riêng.

Giả thuyết là tăng số lượt thực thi sẽ cải thiện loss so với mô hình p block độc lập trong cùng ngân sách tham số. Kiểm tra R = 1 trùng logits và gradient với GPT-p khi cùng trọng số, trạng thái RNG và dữ liệu. R > 1 phải kiểm được cùng địa chỉ tham số, số lần gọi và tổng đóng góp vào gradient.

### 2.2 Depth-wise Activation Feedback

Bắt đầu bằng mô hình đệ quy trên. Trước block j, cộng vào đầu vào chuẩn tín hiệu αⱼ · N(Hʳ⁻¹,ᵖ) của **cùng vị trí byte** từ lượt trước. Đặt tín hiệu bằng 0 ở lượt 1. N là chuẩn hóa theo chiều đặc trưng không affine, αⱼ là hệ số cố định cho thí nghiệm đầu. Lưu bộ nhớ của lượt trước riêng tới khi kết thúc lượt hiện tại. Không ghi đè nguồn khi đi qua các block.

Đây là một đường bổ sung, khác với việc chuyển Hʳ⁻¹,ᵖ sang đầu lượt theo mặc định. Ở j = 1 nguồn tương quan mạnh với đầu vào. Đề xuất thử j = 2 trước, sau đó mới xem xét mọi block. Kiểm tra α = 0 và R = 1 đều loại bỏ nhánh này. Ghi norm của phần thêm và cosine với đầu vào. Không gán cải thiện cho feedback khi chưa tách hiệu ứng thay đổi biên độ.

### 2.3 Temporal Recirculation

Đối chứng riêng dùng R = 1. Trên từng sample, đặt m₀ = 0. Tại vị trí t, đưa H⁰ₜ + β · N(mₜ₋₁) qua chuỗi block causal và dự đoán byte t+1 từ trạng thái cuối zₜ. Sau đó mới cập nhật mₜ = zₜ. Tuyệt đối không dùng zₜ để tính chính zₜ hoặc dùng trạng thái t+1 tại t. Trạng thái có d giá trị trên mỗi hàng, không dùng chung giữa các hàng. β cố định ở lượt khảo sát đầu.

Phụ thuộc này yêu cầu duyệt theo thời gian mặc dù dữ liệu train có thể dùng teacher forcing. Bắt đầu với tham chiếu tuần tự chính xác, chưa giả định có thể dịch cả tensor đầu ra trong cùng pass song song. Khi β = 0, đối chiếu với GPT-p causal toàn chuỗi. Phân biệt sai số kernel của hai đường thực thi bằng đặc tả dung sai được duyệt **trước** khi chạy.

### 2.4 Hybrid Recursive Feedback Transformer

Tại từng t, giữ nguyên mₜ₋₁ trong cả R lượt. Đưa β · N(mₜ₋₁) vào embedding một lần ở đầu lượt 1, không nhân tín hiệu lên R lần. Tính p block mỗi lượt như 2.1 và thêm nhánh chiều sâu từ 2.2 nếu bật. Sau lượt R, phát logits, đặt mₜ = Hᴿ,ᵖₜ và hủy bộ đệm phản hồi theo chiều sâu của token t. Với attention, mỗi cặp (r,j) chỉ đọc K/V cùng cặp từ các vị trí không vượt quá t. Không đọc trạng thái của token tương lai.

Khi α = β = 0, yêu cầu trùng đối chứng Recursive cùng p,R. Khi β = 0 phải thu về 2.2. Khi α = 0, β khác 0, thu được đối chứng đệ quy có kênh thời gian. Khi R = 1 và α = 0, thu về 2.3. Không yêu cầu bằng GPT-6 độc lập nếu trọng số GPT-6 khác nhau.

## 3. Khởi tạo và gradient

Hai giả thuyết khởi tạo projection cuối attention và MLP cần so sánh riêng. Quy tắc theo physical depth là σ = 0,02 / √(2p), cho phép cùng trọng số ban đầu với GPT-p. Theo effective depth là σ = 0,02 / √(2pR), gần quy tắc GPT-pR về biên độ mỗi lần dùng. Với p = 2, R = 3, các giá trị là 0,0100 và 0,00577. Không coi các lần dùng có phương sai độc lập. Khóa thiết kế khởi tạo trước khi so feedback.

Gradient một tham số θⱼ của block dùng chung là tổng các đóng góp từ mọi lần gọi (t,r,j), với đạo hàm ngược bao gồm các đường đi qua feedback và state. Loss lấy trung bình theo nhãn như cũ. Không tự chia thêm gradient cho R. Một lần zero_grad, backward, clip norm toàn cục rồi optimizer step cho mỗi batch. Kiểm tra bằng mô hình trải phẳng với từng bản sao cùng giá trị ban đầu và so tổng gradient bản sao với gradient tham số chia sẻ trước clipping. Phân biệt gradient tổng theo tham số và norm của từng lần gọi. Không ngầm cắt gradient theo thời gian hoặc qua lượt trong cửa sổ train.

## 4. Đối chứng, chi phí và ablation

| Đối chứng dự kiến | Đại lượng giữ cố định | Khác biệt cần công bố |
|---|---|---|
| GPT 2 block và (p=2,R=3) | 443.648 tham số nếu không có tham số phụ | 2 và 6 lần tính block, activation memory và thời gian |
| GPT 6 block và (p=2,R=3) | 6 lần tính block, context, head, số nhãn | 1.232.128 và 443.648 tham số, giới hạn do chia sẻ trọng số |
| Cùng kiến trúc với hai cách khởi tạo | p,R, optimizer, seed dữ liệu | σ, norm, clipping, độ ổn định |
| Ma trận 2 × 2 kênh phản hồi | p,R, trạng thái ban đầu, dữ liệu, khởi tạo | Cả hai tắt, chỉ chiều sâu, chỉ thời gian, cả hai bật |

Chỉ so chi phí tương đương sau khi hạch toán thêm projection, chuẩn hóa, cập nhật state, tính lại prefix, K/V, backward và thông lượng thực. GPT-pR và bản dùng chung không có nhánh phụ có cùng số FLOPs matmul ước tính nếu cùng số lần tính. Latency có thể khác. Nếu thêm tham số học cho α, β hoặc projection, đếm riêng, nêu chênh lệch phần trăm, không gắn nhãn cùng tham số một cách mặc định. Đối chiếu cùng token và cùng compute bằng điểm chấm trực tiếp. Không gộp nhiều checkpoint của một seed.

## 5. Causality, cách ly state và cache

- Đặt lại state về 0 ở đầu từng sample, khi đổi biên tài liệu hoặc đổi hàng độc lập. Không truyền qua batch hoặc cửa sổ lấy mẫu ngẫu nhiên. Với padding, không cập nhật state ở vị trí vô hiệu. Đảo thứ tự batch phải đảo đúng thứ tự đầu ra.
- Thử thay toàn hậu tố, so prefix cắt ngắn với prefix trong chuỗi dài ở nhiều vị trí bao gồm sát biên context. Kiểm từng lượt, block, state và logits trong eval. So A chạy riêng, A sau B, A ghép batch với B. Thay B không được làm thay A. Kiểm tra trên chuỗi dài, mẫu rỗng bị từ chối và reset có chọn lọc.
- Chỉ xem xét KV cache sau khi đường không cache đúng. Khóa theo sample, lượt, block, vị trí và phiên bản state. Cùng ma trận trọng số không đồng nghĩa cùng K/V. Vô hiệu hóa khi đổi sample hoặc khi học lại vị trí lúc trượt context. Đầu tiên so với tính lại toàn cửa sổ. Không đổi định nghĩa cửa sổ hoặc ngầm duy trì thêm lịch sử.
- Đặt feedback bằng 0 và kiểm logits, loss, gradient, RNG khi đường tắt. Kiểm khớp tuyệt đối nếu cùng phép toán. Nếu khác kernel, cần ngưỡng định trước được duyệt. Không tăng dung sai sau khi thấy sai lệch.

## 6. Đề xuất benchmark có kiểm soát

**State Tracking.** Chuỗi thao tác gán, đổi chỗ và truy vấn trên các thanh ghi ký hiệu. Sinh đáp án bằng bộ thực thi xác định. Kiểm soát số thanh ghi, độ dài chuỗi phụ thuộc hữu ích và số thao tác nhiễu độc lập. Báo exact match toàn đáp án, tỷ lệ đúng từng thanh ghi và kết quả theo độ dài. Tạo cặp cùng độ dài byte nhưng khác số bước cần thiết.

**Multi-step Reasoning.** Cung cấp ánh xạ trên một tập nhỏ các ký hiệu, xuất phát từ một ký hiệu, yêu cầu áp dụng k lần. Sinh đồ thị đường đi không lặp trong phạm vi k để tránh lối tắt do chu kỳ. Kiểm soát k, số nhánh nhiễu, thứ tự mô tả và độ dài đầu vào. Hoán vị tên và cân bằng đáp án. Báo exact match theo k, log-loss trên phần đáp án và tỷ lệ lỗi khi chỉ đổi tên. Cả hai benchmark phải vừa context 128 byte hoặc xin duyệt thay đổi riêng.

**Quản trị tập dữ liệu.** Trước khi sinh chính thức, chốt seed generator, mẫu câu, miền biến độ khó và cách chuẩn hóa đáp án. Tách theo họ cấu trúc chuẩn hóa sau đổi tên, không chỉ theo chuỗi bề mặt. Khử trùng cả đầu vào và biến thể tương đương. Train để học, development validation để chọn siêu tham số, confirmation validation để kiểm tra quyết định đã khóa, locked test dùng một lần theo phê duyệt riêng. Nếu sửa mô hình sau confirmation, ghi nhận vòng phát triển mới và cần tập xác nhận độc lập mới. Tách nội suy và ngoại suy độ khó. Không tái đặt tên validation Tiny Shakespeare đã xem thành confirmation hay mở test cũ.

## 7. Điều kiện cần duyệt

Phê duyệt riêng kiến trúc, số lượt, khởi tạo, hệ số và vị trí feedback, ma trận ablation, cách đếm chi phí, giao thức cache, bộ sinh dữ liệu, số seed, tiêu chí chính và ngân sách. Chỉ sau đó mới lập thay đổi mã và đánh giá mới. Tài liệu này không cấp quyền thực thi.
