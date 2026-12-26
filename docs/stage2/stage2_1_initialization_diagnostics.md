# II.1 · Khởi tạo và động lực biểu diễn

[Thiết kế](stage2_design.md) · [Kết quả thô](stage2_1_test_results.json) · [Nhật ký chung](stage2_1_implementation_report.md)

**Phương pháp.** Kiểm tra trực tiếp [GPT.__init__](../../gpt_baseline/model.py) và đối chiếu bằng nhau từng tensor giữa GPT 2 và M1 seed 42. Tạo bản đối chứng mới cùng seed và nhân attn.proj cùng mlp.2 từng block với √(2/6). Giữ nguyên đầu vào tổng hợp [2,16], dropout tắt, R = 3. Độ lệch chuẩn mẫu thực của bốn projection nằm trong 0,009924–0,010041 ở P và 0,005730–0,005797 ở L, phù hợp σ thiết kế 0,010000 và 0,005774.

## Chuyển trạng thái đã đo

Lấy trung bình trên 32 vị trí sau khi tính từng norm, $\delta_r=\lVert H_{r+1}-H_r\rVert/(\lVert H_r\rVert+10^{-12})$ và cosine từng cặp. H₀ là đầu vào Core. JSON còn lưu biến thiên mỗi lần gọi block vật lý trong trường blocks.

| Khởi tạo | Chuyển | Norm vào | Norm ra | Norm thay đổi | δ | Cosine |
|---|---|---:|---:|---:|---:|---:|
| P | 0 → 1 | 0,3163 | 0,5475 | 0,4452 | 1,4124 | 0,5821 |
| P | 1 → 2 | 0,5475 | 0,8916 | 0,4614 | 0,8449 | 0,9017 |
| P | 2 → 3 | 0,8916 | 1,2725 | 0,4665 | 0,5260 | 0,9673 |
| L | 0 → 1 | 0,3163 | 0,4060 | 0,2550 | 0,8087 | 0,7778 |
| L | 1 → 2 | 0,4060 | 0,5841 | 0,2618 | 0,6453 | 0,9216 |
| L | 2 → 3 | 0,5841 | 0,7927 | 0,2675 | 0,4595 | 0,9691 |

| Khởi tạo | Norm gradient | A toàn W1 / W2 | A attention W1 / W2 | A MLP W1 / W2 |
|---|---:|---|---|---|
| P | 7,7417 | 0,8110 / 0,8592 | 0,8040 / 0,8535 | 0,8199 / 0,8654 |
| L | 9,5612 | 0,8581 / 0,8865 | 0,8465 / 0,8735 | 0,8664 / 0,8929 |

Không gặp activation hoặc gradient không hữu hạn, không có norm bằng 0 trong các chuyển trạng thái và nhóm gradient đã đo. Đổi sang L làm norm hidden nhỏ hơn nhưng norm gradient toàn mô hình lớn hơn trên fixture này. Không dùng kết quả để đổi mặc định P.

**Giới hạn diễn giải.** δ giảm và cosine tăng trong khi độ lớn thay đổi tuyệt đối vẫn tăng nhẹ. Stagnation cần cả cập nhật rất nhỏ kéo dài và bằng chứng đầu ra ít thay đổi. Divergence cần sự tăng mất kiểm soát hoặc mất hữu hạn. Overthinking cần bằng chứng chất lượng suy giảm khi tăng lượt trên nhiệm vụ đã kiểm soát. Các phép đo ở một khởi tạo chưa chứng minh bất kỳ hiện tượng nào trong huấn luyện hoặc reasoning.
