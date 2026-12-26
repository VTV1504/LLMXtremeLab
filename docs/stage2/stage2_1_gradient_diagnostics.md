# II.1 · Gradient theo vòng lặp

**Mục tiêu.** Xác minh gradient cộng đúng và định lượng mức cùng hướng trên fixture. [Mã kiểm thử](../../tests/test_recursive_gpt.py) · [Dữ liệu từng R](stage2_1_test_results.json) · [Nhật ký chung](stage2_1_implementation_report.md).

GPT trải phẳng có 2R bộ tham số block khác địa chỉ, nạp cùng giá trị tương ứng. Cùng embedding, norm và head. Seed 42, [2,16], dropout tắt, autograd bật. CE trung bình 32 nhãn, không clip hay step. Với mỗi tham số θ, kiểm $\nabla_\theta J=\sum_r g_r$ trước clip. Mỗi $g_r$ đã tính đến mọi đường về loss sau lần gọi đó. So riêng embedding, position và norm cuối. Không chia gradient thêm cho R.

## Đã đo ở R = 3, initialization theo P

Nối các gradient trong từng nhóm thành vector theo thứ tự tham số. Nhóm toàn block gồm hai LayerNorm. Từng hàng ghi ba norm, ba cosine theo thứ tự cặp (1,2), (1,3), (2,3), norm tổng và $A_g=\lVert\sum_r g_r\rVert_2/(\sum_r\lVert g_r\rVert_2+10^{-12})$.

| Block và nhóm | Norm 1 / 2 / 3 | Cosine 12 / 13 / 23 | Norm tổng | A |
|---|---|---|---:|---:|
| W1 toàn bộ | 3,7821 / 1,7713 / 1,2386 | 0,4668 / 0,1873 / 0,7650 | 5,5082 | 0,8110 |
| W1 attention | 2,5424 / 1,0503 / 0,6157 | 0,3980 / 0,1429 / 0,7184 | 3,3835 | 0,8040 |
| W1 MLP | 2,7991 / 1,4260 / 1,0745 | 0,5168 / 0,2173 / 0,7918 | 4,3454 | 0,8199 |
| W2 toàn bộ | 2,5788 / 1,4491 / 1,2139 | 0,6778 / 0,3358 / 0,8222 | 4,5037 | 0,8592 |
| W2 attention | 1,6810 / 0,8332 / 0,6337 | 0,6513 / 0,2993 / 0,7912 | 2,6868 | 0,8535 |
| W2 MLP | 1,9550 / 1,1854 / 1,0352 | 0,6989 / 0,3616 / 0,8379 | 3,6137 | 0,8654 |

| R | Norm gradient toàn mô hình | A của W1 | A của W2 |
|---:|---:|---:|---:|
| 1 | 5,3209 | 1,0000 | 1,0000 |
| 2 | 6,7146 | 0,8600 | 0,8977 |
| 3 | 7,7417 | 0,8110 | 0,8592 |
| 4 | 8,5239 | 0,7846 | 0,8379 |

Cặp 1–3 ở W1 attention có cosine 0,1429, thấp hơn cặp 2–3. Ở R = 3 mọi cặp trên đều dương. Có khác biệt hướng nhưng chưa thấy cặp đối nghịch trên mẫu này. Không có norm bằng 0 ở các nhóm trên. Fixture zero riêng cho cosine không xác định và lưu null. R = 1 không có cặp.

Sai số cộng lớn nhất 1,49 × 10⁻⁸. [Kiểm đúng](stage2_1_correctness_report.md) ghi chi tiết vị trí. Chưa đo quỹ đạo huấn luyện. Đề nghị theo dõi norm trước clip trong T1, không can thiệp gradient hay thay optimizer.
