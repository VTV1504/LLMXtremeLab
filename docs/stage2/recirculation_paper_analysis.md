# 2-0b · Recirculation trong bài báo gốc

**Nguồn chính** — Michael C. Mozer, Shoaib Ahmed Siddiqui, Danny Sawyer, Sunny Sanyal và Rosanne Liu, [Recirculation, arXiv:2608.17981v3](https://arxiv.org/abs/2608.17981v3), bản sửa 28/09/2026. Đọc [toàn văn HTML và phụ lục A–D](https://arxiv.org/html/2608.17981v3). Các đánh giá và cách ánh xạ sang GPT của dự án được ghi riêng bên dưới. Chưa đối chiếu mã thực thi của tác giả.

## Cơ chế được xác nhận

Ở [§1–2, hình 3–4 và phương trình 1–2](https://arxiv.org/html/2608.17981v3#S2), bài toán là đưa thông tin đã được ngữ cảnh hóa ở tầng sâu trở về tầng thấp để vị trí sau có thể dùng nó sớm hơn. Ký hiệu $z_{i,j,\ell}$ là residual **sau** tầng $\ell$, tại vị trí đầu vào $j$ trong lần cập nhật $i$. Chọn nguồn $s>d$ và đích $d$. Đặt $D_t=z_{t,t,d}$, $S_t=z_{t,t,s}$. Viết lại phép trộn cho một lần cập nhật bổ sung

$$
z_{t+1,t,d}=\beta D_t+\alpha\frac{\lVert D_t\rVert_2}{\lVert S_t\rVert_2}S_t.
$$

Cấu hình thường dùng giữ β = 1. Chuẩn L2 theo chiều đặc trưng khớp độ lớn nguồn với đích trước khi nhân α. Đây là phép cộng có kiểm soát, tổng hệ số có thể vượt 1. [§4.3 và phụ lục B.3](https://arxiv.org/html/2608.17981v3#S4.SS3) phân tích độ bền khi đổi chuẩn hóa và cách tăng dần α ở đầu cửa sổ. LayerNorm trong Pre-LN vẫn có nhiệm vụ riêng.

**Chỉ số vị trí thứ hai vẫn bằng t.** Đọc logits của t ngay sau lần xử lý đầu. Ở nhịp tiếp theo, cập nhật vị trí t trong khi xử lý t+1. [Hình 3c](https://arxiv.org/html/2608.17981v3#S2.F3) và [phụ lục A](https://arxiv.org/html/2608.17981v3#A1) phân biệt các cột đã cố định, đang tính và chưa đến lượt. Bài dùng một lượt bổ sung cho mỗi vị trí.

```text
Nhịp      cột 1             cột 2             cột 3
  1       A₁ → logits₁
  2       B₁ đã trộn   →    A₂ → logits₂
  3       cố định B₁        B₂ đã trộn   →    A₃ → logits₃
         └─────────── các cột cũ khả dụng cho attention ──┘
```

A là lần đầu, B là tái tính từ điểm trộn. Trong cùng một layer, causal attention cho phép cột mới đọc K/V của cột vừa sửa, chiều ngược bị chặn. Không phát lại logits cũ. Một vòng depth-wise trên cùng chuỗi có thể chạy song song theo token với mask causal và đọc kết quả sau vòng cuối. Với Recirculation, cần thứ tự nhịp kể cả khi biết toàn bộ prompt. Hai cột đang hoạt động có thể được xử lý chung trong từng layer. [§5.2](https://arxiv.org/html/2608.17981v3#S5.SS2) thảo luận chi phí prefill và khả năng gom nhóm như hướng tương lai. Tuyên bố độ trễ decode nhỏ phụ thuộc phần cứng và cách chạy.

**Forward và backward.** Feedback mang giá trị activation cả khi tắt autograd. Backpropagation mang đạo hàm từ loss ngược đồ thị. [§4.6](https://arxiv.org/html/2608.17981v3#S4.SS6) và [phụ lục D.5](https://arxiv.org/html/2608.17981v3#A4.SS5) xét thêm hệ số học được dạng scalar hoặc vector, cố định theo mẫu hoặc phụ thuộc token. Biến thể adaptive dùng MLP nhận cặp nguồn và đích để sinh hệ số theo chiều, học qua BPTT với backbone đóng băng. Có đối chứng fine-tuning. Điều chỉnh biên độ không quyết định dừng vòng. Dự án chưa đề xuất huấn luyện controller.

## Bằng chứng và giới hạn áp dụng

- [§4.1–4.2, bảng 1](https://arxiv.org/html/2608.17981v3#S4.T1) báo cáo Gemma3 4B PT với (s,d,α) = (15,8,0,09) giảm PPL tương đối 0,09–0,62% trên mười tập. Cặp không phù hợp có thể làm PPL tăng. Kết quả khi bỏ BOS của mô hình vốn dựa vào BOS không chuyển trực tiếp sang GPT byte huấn luyện từ đầu không BOS.
- [§4.4, hình 7–9](https://arxiv.org/html/2608.17981v3#S4.SS4) khảo sát họ mô hình khác, temperature, lặp đoạn block không huấn luyện và token hưởng lợi. [§4.5, bảng 2 và hình 12](https://arxiv.org/html/2608.17981v3#S4.SS5) cho thấy tác động tùy nhiệm vụ, có cả giảm điểm WinoGrande và HellaSwag. Không suy từ PPL ra khả năng reasoning. Không kế thừa cách dùng một phần test để thích nghi trong một nhánh nghiên cứu.
- **Nhận xét khi đọc v3.** [Bảng 1](https://arxiv.org/html/2608.17981v3#S4.T1) và [bảng B.2](https://arxiv.org/html/2608.17981v3#A2.T2) ghi α khác nhau cho Gemma3 4B PT thiếu BOS, lần lượt 0,15 và 0,10. Không lấy hàng này làm mặc định. Chưa xác minh được chi tiết kernel, layout cache và cách xử lý norm bằng 0 của tác giả.

## Suy luận kỹ thuật riêng cho dự án

Với β = 1 và góc θ giữa S và D, độ lớn cập nhật tương đối là |α|, thành phần trực giao tương đối là $|\alpha|\sqrt{1-\cos^2\theta}$, còn bình phương tỷ lệ norm mới là $1+2\alpha\cos\theta+\alpha^2$. Nguồn gần song song có thể chủ yếu đổi biên độ. Vì thế cần đo cả góc, hướng ngẫu nhiên và đối chứng thay đổi norm. Mức giảm PPL 0,25% tương ứng $\log_2(0,9975)\approx-0,00361$ BPB nếu áp cùng phân phối byte. Đây là minh họa thang đo, không dự báo hiệu ứng.

[Đề xuất I.5, mục 2.3](../phase1_5/stage2_design_proposal.md) tiêm trạng thái t−1 vào embedding t. Đường đó thay đổi token nhận và bỏ qua cơ chế sửa cột cũ. Giữ nó ngoài M2 và M3-B. [Đặc tả lịch tính cho dự án](recirculation_feasibility.md) đưa ra tiêu chí phân biệt trực tiếp.
