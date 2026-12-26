# II.1 · Kết quả kiểm đúng M1

[Đặc tả](stage2_design.md) · [Ngưỡng đã khóa](acceptance_test_plan.md) · [Kết quả thô](stage2_1_test_results.json) · [Nhật ký chung](stage2_1_implementation_report.md)

## Đã đo ngày 25/12/2026

8/8 test [II.1](../../tests/test_recursive_gpt.py) và 13/13 test hồi quy được chọn đạt. CPU FP32, seed 42, 4 luồng. Chuỗi byte tổng hợp lấy (17i+3) mod 251, reshape [B,T+1] rồi dịch nhãn một byte. Không BOS. 0 bước cập nhật. Không đọc dữ liệu test hoặc tính điểm validation mới.

| Test | Kết quả thực tế |
|---|---|
| test_reference | Nạp strict [B 2 block seed 42 bước 4.000](../../runs/phase1_5/calibration/B-d2-s42-lr10/step-4000.pt) qua checked để đối chiếu R = 1. Hai đầu ra block, logits và CE cùng khớp tuyệt đối. Greedy nối 4 byte [32,116,104,101] từ prompt 127 byte và trượt context giống nhau. evaluate trên 145 nhãn tổng hợp cũng khớp |
| test_contract | Từ chối T = 0, 129, tensor sai rank, đối số nhãn, R ngoài 1…4 hoặc sai kiểu, core rỗng và số block vật lý không khớp |
| test_registration | R = 1/2/3/4 có 2/4/6/8 lần gọi, đúng đối tượng theo thứ tự, 20 địa chỉ tham số khác nhau, 20 mục AdamW, 443.648 phần tử trainable. Head trả đúng F.linear với token.weight. Byte 255 vắng ở input vẫn nhận gradient |
| test_causality | Tại R = 3, so đủ 6 hidden sau từng block và logits. Prefix 1, 2, 64, 127, 128. Đổi hậu tố tại bốn điểm có byte còn lại. Thử đảo hàng, sửa mẫu khác, tách mẫu và gọi lại sau mẫu khác. 56 phép so cùng kích thước và 42 phép so đổi kích thước đều đạt |
| test_gradient_sum | So GPT trải phẳng với R = 1…4. 40 phép so exact, 48 phép so tổng gradient FP32 đều đạt. [Chẩn đoán](stage2_1_gradient_diagnostics.md) |
| test_initialization | 52 phép so exact, 32 phép so cộng gradient đạt. Chỉ 4 projection được rescale trong đối chứng. [Số đo](stage2_1_initialization_diagnostics.md) |
| test_trace | Train mode có dropout, cùng RNG. Logits và 20 gradient khớp tuyệt đối, RNG cuối khớp và số tham số giữ nguyên. Đúng nhãn round, block vật lý và lượt thực thi, trace theo từng token. Không còn hook sau lỗi observer giả lập |
| test_zero_and_nonfinite | Cosine zero norm trả null, alignment khi tổng triệt tiêu bằng 0, bắt đúng NaN/Inf và từ chối gradient không hữu hạn |

CE checkpoint trên 32 nhãn tổng hợp là 19,602062 nat/byte ở cả hai đường. Mẫu không theo phân phối văn bản. Số này chỉ kiểm đối chiếu, không phải benchmark chất lượng.

## Sai số lớn nhất

Chỉ số tensor tính từ 0. Sai số tương đối dùng mẫu số max(|tham chiếu|, 10⁻¹²). Hai cực đại có thể ở hai vị trí khác nhau. Tiêu chí nghiệm thu cộng ngưỡng tuyệt đối và tương đối theo từng phần tử.

| Fixture | Max tuyệt đối và vị trí | Max tương đối và vị trí |
|---|---|---|
| Mọi phép exact | 0, không có điểm sai | 0 |
| Đổi shape prefix hoặc batch | 4,7684 × 10⁻⁷ tại logits prefix 127 [0,124,169] | 0,045113 tại block 3 prefix 2 [1,1,66] |
| Tổng gradient R = 2…4 | 1,4901 × 10⁻⁸ tại R3 blocks.0.attn.proj.weight [26,95] | 0,004566 tại R4 blocks.1.mlp.2.weight [62,294] |
| Tổng gradient thử hai khởi tạo | 1,4901 × 10⁻⁸ tại P blocks.0.attn.proj.weight [26,95] | 0,007194 tại L blocks.1.attn.qkv.weight [204,94] |

Sai số tương đối lớn xuất hiện ở giá trị gần 0. Mọi phần tử qua ngưỡng ban đầu. Không nới dung sai và không cần đối chiếu FP64. Không thấy causal leakage trong các fixture. Chưa chứng minh cho mọi input hay phần cứng.

**N/A** cho cache, temporal, feedback, adaptive và resume trainer mới. 15 test cũ ngoài nhóm được chọn chưa chạy lại. T1, F1, T2, S và đánh giá toàn tập chưa chạy.
