# 2-0b · Thiết kế tám nhóm mô hình

**Đang đề xuất.** M0 và các GPT độc lập đã có. M2 ánh xạ [cơ chế của Mozer và cộng sự](recirculation_paper_analysis.md) lên M0. Các tổ hợp còn lại là thiết kế thí nghiệm của dự án. Chưa sửa mã hoặc tạo trọng số.

## Hợp đồng chung

Giữ [cấu trúc block, tokenizer và head](architecture_inventory.md). Đặt p là số block Prelude độc lập, c là số block vật lý trong Core, R là số lượt Core, K là số lượt feedback bổ sung. Độ sâu vật lý $n=p+c$, chiều sâu thực thi cơ sở $L=p+cR$. Không thêm projection, embedding lượt, norm có affine mới hay tham số học cho hệ số. Một GPT độc lập có thể được ký hiệu như R = 1. Định danh đích d ngay sau block Prelude thứ d, nguồn $s=p+(r-1)c+j$ sau block j của lượt r, trước LayerNorm cuối.

```text
ids [B,T] → embedding [B,T,128] → P₁ → P₂ (→ P₃) → (C₁ → C₂) × R → LN → head
                                        ↑ D                 ↓ S
                                        └── trộn L2 tại D ──┘
A   sửa cùng vị trí, tính lại phần sau D, đọc kết quả mới
B   giữ kết quả lần đầu, sửa cột cũ để vị trí mới đọc
```

D có thể ở P₁, P₂ hay P₃ nếu tồn tại. D và S có shape [B,T,128] khi xử lý cả chuỗi, [B,1,128] khi đọc một vị trí. Logits [B,T,256]. Với F là chuỗi c block đã gồm residual, $H_0=P(X)$ và $H_r=F(H_{r-1};\theta)$ cho r từ 1 tới R. Cùng tham số θ qua các lượt. Không cộng thêm residual bao quanh F.

## Cấu hình đại diện

| Nhóm | Cấu trúc và câu hỏi | n | Tham số | L và phần bổ sung |
|---|---|---:|---:|---|
| M0 | GPT nhẹ 2, trung gian 4 hoặc lịch sử 6. Mốc gốc cho từng phép so | 2/4/6 | 443.648 / 837.888 / 1.232.128 | 2/4/6 |
| M1 | Lặp nguyên hai block, p = 0, c = 2, R = 3. Đo chia sẻ khi giữ số tham số | 2 | 443.648 | 6 |
| M1 có Prelude | p = 2, c = 2, R = 2. Đối chứng trực tiếp cho cả hai hybrid | 4 | 837.888 | 6 |
| M2 | GPT 4 hoặc 6 độc lập với [lịch thời gian](recirculation_feasibility.md), K = 1 | 4/6 | 837.888 / 1.232.128 | 4/6 và sửa cột cũ |
| M3-A | Prelude 2, Core hai block × 2, K = 1. Tín hiệu sâu cùng vị trí có ích khi tính lại hay không | 4 | 837.888 | 6 + 4 nếu d = 2 |
| M3-B | Cùng Prelude và Core, K = 1 theo thời gian. Tín hiệu có giúp các vị trí sau hay không | 4 | 837.888 | 6 và sửa cột cũ |
| M4 | GPT sâu độc lập khớp số lần tính của đối thủ. Có thể dùng lại GPT 6 cho M1 | 6/10 | 1.232.128 / 2.020.608 | 6/10 |
| M5 | GPT 4 độc lập và feedback chiều sâu, đích 2 | 4 | 837.888 | 4 + 2 |
| M6 | Thay hướng nguồn của M3-A hoặc M3-B bằng hướng ngẫu nhiên cùng norm, giữ lịch tương ứng | 4 | 837.888 | Như M3-A/B |

M4 là vai trò đối chứng. GPT 6 hiện có chỉ được tính một lần. GPT 10 chưa có checkpoint. Nếu p = 3 và c = 2, n = 5, P = 1.035.008 và L = 3 + 2R. Khi đó cần GPT 5 độc lập nếu đòi khớp tham số. Không ghép nhầm GPT 4 hoặc 6.

## Phép tính đề xuất

```text
schedule = prelude + repeat_references(core, R)
if temporal and K == 1:
    return temporal_first_read(schedule, d, s, mix)
A = run_causal(schedule, X, capture=[d, s])
if K == 0:
    return head(A.last)
D_new = mix(A[d], A[s], alpha)
B = run_causal(schedule[d+1..L], D_new, original_positions)
return head(B.last)
```

- **M3-A/M5** dùng $D'=D+\alpha S\lVert D\rVert/\max(\lVert S\rVert,10^{-12})$ theo từng vị trí. Tái tính suffix từ d+1 qua hết các lượt Core. Giữ nguyên kết quả phần dưới d. K = 1 chỉ sửa một lần. So với nhánh K = 1, α = 0 chạy đủ chi phí. Đây là một biến thể riêng so với tiêm vào từng lượt trong bản I.5.
- **M2/M3-B** gọi đúng lịch cột cũ trong [đặc tả](recirculation_feasibility.md). Mỗi lần gọi logic của Core có cache riêng. M3-B chỉ lấy nguồn đã chỉ định của lần đầu tại t để sửa t trong nhịp t+1. Không dùng kết quả sửa để thay logits t.
- **M6** dùng vector Gaussian độc lập trên 128 chiều, chuẩn hóa L2 rồi nhân norm đích và α. Stream riêng theo seed, sample, vị trí và lượt, tái sử dụng đúng cùng vector khi tính lại prefix. Không xáo trộn mẫu hay lấy nguồn từ token tương lai. Đo thêm đối chứng song song với D để kiểm tra thay đổi biên độ. M6 giữ norm phần cộng, chưa bảo đảm norm kết quả bằng nhánh thật.
- **Biên suy biến.** K = 0 loại bỏ feedback. Với α = 0, β = 1, eval phải khớp backbone. Khi train, dropout mới ở lượt tái tính có thể gây khác biệt. Dùng cùng mask theo vị trí và lần gọi logic cho phần tái tính trong cặp kiểm tra, hoặc tắt dropout khi kiểm đồng nhất. Không dùng chung mặt nạ giữa các lượt R độc lập. So thêm đối chứng chạy cùng lịch và cùng chính sách dropout khi train.

## Tham số và chi phí

P(n) tính theo trọng số duy nhất. Với N nhãn, chiều h = 128 và V = 256, dùng xấp xỉ I.5 $6N[L(12h^2+2Th)+hV]$ cho train dense, hệ số 2 thay 6 khi chỉ forward. M1 toàn lõi có ít hơn GPT 6 khoảng 64,0% tham số, cùng 8.454.144 FLOP train ước tính mỗi nhãn, gấp 2,87 lần GPT 2. M1 có Prelude tiết kiệm khoảng 32,0% so với GPT 6.

Với A thay L bằng L + K(L−d) nếu tái tính đầy đủ, cộng chi phí trộn và hạch toán riêng nhánh không nhận gradient. Với B dùng số lượt trong [phân tích cache](recirculation_feasibility.md) và đếm từng số key hữu hiệu của query, không gọi GPT 10 là khớp chính xác theo thời gian. FP32 tốn 4P byte cho trọng số, khoảng 16P byte nếu tính thêm gradient và hai moment AdamW, chưa gồm activation. Một trace [4,128,128] FP32 tốn 0,25 MiB mỗi điểm lưu. Chia sẻ tham số vẫn phải lưu activation theo lượt khi backward.
