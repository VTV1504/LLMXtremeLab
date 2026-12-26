# F · Kế hoạch khảo sát mức sẵn sàng cho Giai đoạn II

**Chỉ là kế hoạch thiết kế trên giấy, chờ duyệt.** Bảng này dùng hiện trạng đã đọc trong A để đặt câu hỏi cho F. Không bổ sung module, thay đổi forward hay tạo benchmark mới. Không bắt đầu Giai đoạn II.

## Phạm vi khảo sát dự kiến

| Hạng mục | Điểm xuất phát của Giai đoạn I | Việc cần thiết kế và bằng chứng cần có sau duyệt |
|---|---|---|
| Shared Transformer Block | Block tách riêng, GPT hiện tạo n instance | Đặc tả một instance dùng lại. Kiểm tra identity, storage, số lần gọi, gradient từ từng lần và đếm một lần trong optimizer. |
| Fixed-depth recursion | Độ sâu cấu hình là số block độc lập | Tách số block duy nhất khỏi số lượt cố định. Kiểm tra một lượt tương đương đối chứng có cùng trọng số và không có feedback. |
| Intermediate hidden states | Forward chỉ trả logits | Xác định điểm quan sát trước/sau residual và sau mỗi lượt. Khi tắt trace không lưu đồ thị thừa, logits không đổi. |
| Per-token activation feedback | Tensor có dạng [B,T,d] | Xác định nguồn tín hiệu cùng vị trí, cùng sample từ lượt trước, chiều, phép kết hợp, gradient và giá trị khởi tạo. Không trộn theo tương lai. |
| Depth-wise feedback | Chưa có kênh phản hồi | Lập sơ đồ phụ thuộc theo lượt và block. Tín hiệu sâu chỉ chuyển sang lượt sau đã xác định, không tạo vòng phụ thuộc trong cùng lượt. |
| Temporal Recirculation | Dữ liệu lấy cửa sổ ngẫu nhiên | Chỉ khảo sát trạng thái từ vị trí quá khứ của cùng chuỗi. Bắt buộc reset khi đổi sample. Không chuyển trạng thái giữa các cửa sổ ngẫu nhiên. Cần duyệt giao thức riêng nếu muốn nối chuỗi. |
| Causal prefix invariance | Kiểm thử prefix và độc lập giữa mẫu đã có | Đề xuất thay hậu tố, cắt chuỗi, đổi thứ tự batch, reset và gọi lặp ở nhiều độ dài. Đối chiếu từng lượt và logits. |
| KV-cache | Sinh hiện tính lại cửa sổ và đánh số vị trí từ 0 | Xác định cache theo sample, lượt, block, vị trí và phiên bản trạng thái. Chỉ tái sử dụng khi K/V cũ bất biến. Khi context trượt hoặc trạng thái đổi, cần tính lại phần mất hiệu lực. Đối chiếu full forward trước mọi tuyên bố tăng tốc. |
| Parameter-matched | 2 block có 443.648 tham số | Đếm tham số học duy nhất, kể cả projection hoặc gate mới nếu được duyệt. Công bố sai lệch tuyệt đối và tỷ lệ. |
| Compute-matched | 6 block có 6 lần thực thi mỗi token | So cả số lần gọi, FLOPs của các phép bổ sung, throughput và wall time. Sáu lần thực thi chưa đủ đảm bảo bằng compute. |
| State Tracking Benchmark | Chỉ có next-byte prediction trên văn bản | Đề xuất chuỗi cập nhật trạng thái với đáp án xác định, kiểm tra tách ví dụ theo chuỗi thao tác và độ dài. Chấm exact match trạng thái cuối theo độ dài. |
| Multi-step Reasoning Benchmark | Chưa có nhãn số bước suy luận | Đề xuất bài toán hợp thành với số bước biết trước, tách mẫu và template giữa tập, chấm exact match theo số bước. Cần duyệt dataset, split và cách chấm độc lập. |

## Câu hỏi interface cần chốt trong F

Dưới đây là tên và hợp đồng dữ liệu dự kiến để thảo luận, chưa phải API có thể gọi.

- **Chung**. Đầu vào là ID byte [B,T], đầu ra mặc định là logits [B,T,256]. Tách cấu hình số block duy nhất, số lượt cố định và cờ quan sát ra khỏi cấu hình GPT gốc. Không đưa nhãn tương lai vào forward. Khi không yêu cầu trace, hợp đồng đầu ra tương thích với cách tính loss hiện tại.
- **Recursive GPT**. Dự kiến mô tả phép chuyển `step(hidden, pass_index)` nhận và trả [B,T,d], không có trạng thái ẩn toàn cục. Cần phân biệt lượt thực thi với layer vật lý trong log. Đặc tả gradient qua các lượt trước khi triển khai.
- **Hybrid Recursive Feedback Transformer**. Dự kiến khảo sát `step(hidden, pass_index, state, reset_mask)` trả hidden và trạng thái kế. Xác định kiểu trạng thái theo token, độ sâu và thời gian, vòng đời, ranh giới reset và khả năng vô hiệu hóa từng đường feedback. Không ngầm duy trì state trong module. Kênh thời gian chỉ dùng thông tin có sẵn tại bước dự đoán.
- **Quan sát và cache**. Trace tùy chọn có định danh lượt và block. Tách cache suy luận khỏi state của thuật toán. Chưa bật cache cho đến khi có kiểm chứng prefix và đối chiếu logits.

## Điều kiện kết thúc khảo sát F sau phê duyệt

Dự kiến tạo duy nhất tài liệu thiết kế `docs/phase1_5/stage2_design_proposal.md` gồm sơ đồ phụ thuộc, hợp đồng state/reset, ma trận đối chứng, kế hoạch kiểm thử, chi phí dự kiến và danh sách quyết định còn mở. Không cần tài nguyên huấn luyện cho phần thiết kế. Chưa phê duyệt dataset đánh giá mới, kiến trúc mới hay chuyển giai đoạn. Không đưa Adaptive Halting, Hierarchical Reasoning hoặc Quantization vào F.
