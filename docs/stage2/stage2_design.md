# II.1 · Đặc tả M1 thuần trước triển khai

25/12/2026 · [Yêu cầu](../../prompts/phase_2/2-1.md) · [Kế hoạch kiểm đúng](acceptance_test_plan.md) · [Kiến trúc gốc](architecture_inventory.md)

## Quyết định và giới hạn

Chỉ triển khai recurrence theo chiều sâu, lịch cố định, quan sát tùy chọn và fixture CPU. Tách package recursive_gpt, kế thừa GPT để giữ tên khóa state_dict, ModelConfig.layers là P vật lý, embedding, vị trí, Block, khởi tạo, generate và head buộc trọng số. Không thêm state xuyên mẫu, tham số phụ, loss phụ, cache hay Trainer. Hợp đồng logits tương thích với evaluate và validation_batches. Dùng tensor tổng hợp, chỉ nạp checkpoint vào đường R = 1 để đối chiếu, không chấm corpus.

```text
IDs → Token + Position → Dropout → Prelude(p) → [Core(c)] × R → Coda(q) → LN → Head
M1                              → W1 W2 → W1 W2 → W1 W2               → LN → Head
```

Cho $P=p+c+q$ và $L=p+cR+q$, p và q không âm, c ≥ 1. Đầu vào int64 [B,T], 1 ≤ T ≤ 128, byte 0…255. Với $E=Dropout(E_{tok}[X]+E_{pos}[0:T])$, $H_0=Prelude(E)$, $H_{r+1}=F_\theta(H_r)$, $F_\theta=W_c\circ\cdots\circ W_1$, $Z=LN(Coda(H_R))E_{tok}^T$. E và H có shape [B,T,128], Z là logits [B,T,256]. Pha r không đặt lại vị trí. Mỗi block Pre-LN có hai residual, SDPA causal Q/K/V [B,4,T,32], GELU 128 → 512 → 128, dropout 0,1. Mỗi lượt gọi dropout riêng.

```text
x = embed(ids)
x = apply_once(prelude, x)
for r in 1..R:
    start = x
    for index in core_indices:
        x = blocks[index](x)
        observe_detached_if_requested(index, r, x)
    observe_change_if_requested(start, x)
return tied_head(norm(apply_once(coda, x)))
```

Luồng mặc định trả logits. Observer tùy chọn nhận bản quan sát không mang gradient, không giữ hidden trên model. Lưu thống kê token theo batch khi yêu cầu, mặc định chỉ tổng hợp. Thứ tự round và block hiệu dụng từ 1. Gradient tham số shared là tổng đóng góp từ R lần gọi khi trải phẳng, không chia thêm cho R. Chỉ bản đối chứng trong test có các block độc lập sao chép giá trị.

## Hạch toán và phương án khảo sát

M1 đặt p = q = 0, c = 2, R = 3, P = 2, L = 6. Chỉ thay R từ 1 tới 4 khi kiểm đúng. $N=256d+Td+2d+P(12d^2+4d)$ với T trong hạng embedding là context tối đa 128, d = 128. N = 443.648. Kiểm [mã GPT](../../gpt_baseline/model.py) cho thấy σ hai projection residual mỗi block là $0,02/\sqrt{2P}$. Giữ σ = 0,01. Đối chứng fixture nhân đúng hai projection mỗi block với $\sqrt{P/L}$ để có σ ≈ 0,005774, cùng mẫu khởi tạo.

Mỗi token, mỗi lượt block có khoảng $2(4d^2+2Td)$ FLOP attention dense và $2(8d^2)$ FLOP MLP ở forward. Head tốn $2dV$ một lần. Train xấp xỉ ba lần forward. Activation lưu cho backward tăng theo L, ít nhất phải dự trù các tensor cỡ B×T×d, cả MLP 4d và workspace attention tùy kernel. AdamW hai moment FP32 cần 8N byte, weight và gradient thêm 8N. Không suy thời gian từ dung lượng trọng số.

| Lựa chọn | Biểu thức và shape | Tham số và chi phí tăng | Giả thuyết và rủi ro |
|---|---|---|---|
| M1 thuần | F(H) cùng [B,T,d] | 0 khi tăng R, thêm c lượt mỗi vòng | Tinh chỉnh latent, có thể bão hòa hoặc khuếch đại residual |
| Input injection trên giấy | F(H + λE), λ cố định | 0, O(BTd) mỗi vòng | Giữ tín hiệu đầu, có thể lấn trạng thái đã học |
| Loop embedding trên giấy | F(H + eᵣ), e [R,d] broadcast | Rd, 384 nếu R = 3, cộng BTd mỗi vòng | Phân biệt lượt nhưng giới hạn ngoại suy R |
| Fusion trên giấy | [H,F(H)] [B,T,2d] nhân A [2d,d] | 2d² = 32.768 nếu dùng chung không bias, 4BTd² FLOP/lượt | Có thể cân bằng hai nguồn, làm nhiễu so sánh tham số |
| Prelude/Coda | p và q block riêng cùng shape | (p+q) × 197.120 và p+q lượt so với core thuần | Tách xử lý đầu/cuối, thêm capacity. Chỉ hỗ trợ cấu hình, không thí nghiệm |

Depth-wise feedback đưa tín hiệu sâu về cùng vị trí qua nhánh thêm. Temporal Recirculation sửa cột cũ để vị trí sau đọc bằng attention. Tiêm hidden token trước vào embedding mới là cơ chế khác. Feedback mang activation ở forward, backpropagation tính đạo hàm. Chưa làm M2/M3-A/B/M5/M6. M4 là đối chứng chi phí. Không chạy F1/T1/T2/S, không dùng test, không áp dụng probe II.0B để dự báo chất lượng.
