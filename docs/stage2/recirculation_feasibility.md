# 2-0b · Khả năng tích hợp và kiểm tra tạm

**Kết luận kỹ thuật.** Có thể đọc residual ngay bằng hook. M2 cần thay lịch xử lý attention trong một đường thực thi riêng. Hook chỉ thu thập đầu ra của forward hiện tại chưa đủ để sửa lịch sử mà token kế tiếp sẽ đọc. Đây là đánh giá khả thi, chưa có benchmark M2.

## Đã xác nhận trong repository

[Block và GPT](../../gpt_baseline/model.py) giữ residual cùng chiều từ đầu đến cuối. Có thể đặt điểm đọc sau block, trước norm cuối. [diagnostics.activations](../../phase1_5/diagnostics.py) đã tháo hook trong finally và trả lại mode. Có thể gọi lại đúng đối tượng Block với cùng tham số. Sequential hiện tạo từng đối tượng độc lập, trả logits và không xuất K/V. Generate tính lại toàn prefix, chưa hỗ trợ ghi đè K/V ở một vị trí.

**Đo tạm ngày 25/12/2026.** Python qua stdin, CPU FP32 bốn luồng, inference_mode, eval, 12 checkpoint B bước 4.000 nạp strict bằng cấu hình tương ứng. Dùng 512 byte đầu train theo [probe của engine](../../phase1_5/engine.py), [4,128]. Cả 12 cho logits bằng tuyệt đối khi bật và tắt hook chỉ đọc. Mỗi hook trả bản sao [4,128,128]. Tính tỷ số L2 nguồn/đích và cosine trên trục cuối, lấy median của 512 vị trí riêng từng seed. Bảng theo thứ tự 42, 43, 44. Số tầng đếm từ 1.

| Backbone và cặp s → d | Median tỷ số norm | Median cosine | Thành phần trực giao ước tính tại α = 0,05 |
|---|---|---|---|
| 2 block, 2 → 1 | 1,4647 / 1,5409 / 1,5674 | 0,9182 / 0,9013 / 0,9101 | 1,98–2,17% |
| 6 block, 4 → 2 | 1,2810 / 1,2978 / 1,3044 | 0,9158 / 0,9049 / 0,9131 | 2,01–2,13% |
| 6 block, 6 → 2 | 1,6178 / 1,6734 / 1,7239 | 0,7570 / 0,7722 / 0,7299 | 3,18–3,42% |

Cột cuối dùng công thức với **cosine trung vị** trong [phân tích](recirculation_paper_analysis.md), chưa tiêm feedback. So 4 → 2 với 6 → 2 giữ nguyên đích và đoạn cần tính lại. 6 → 2 đưa vào nhiều thành phần khác hướng hơn, cũng có thể gây nhiễu lớn hơn. Chỉ có một đoạn train liên tiếp, chưa biết mức đại diện cho validation hay tác dụng đối với loss.

## Lịch M2 đề xuất theo phương trình 1–2 và hình 3c

Chọn đích sau block d, nguồn sau s, tổng số lần gọi thông thường L. Đặt $U_t$ là đầu ra đích lần đầu, $V_t$ là nguồn lần đầu, mỗi hàng [B,1,128]. Với $\epsilon=10^{-12}$ đặt $W_t=U_t+\alpha V_t\lVert U_t\rVert_2/\max(\lVert V_t\rVert_2,\epsilon)$. Đây là quy ước số học đề xuất. Nếu nguồn bằng 0, phần thêm bằng 0. Không lấy norm qua thời gian hay qua batch.

**Tham chiếu không cache, chỉ dùng để kiểm đúng sau phê duyệt.** Phần đến d không nhận feedback nên có thể tính song song causal. Tại nhịp t, ghép các hàng đích đã sửa ở 1…t−1 với đích gốc của t. Tính lại phần trên cho prefix này, đọc duy nhất hàng cuối. Quy tắc này bảo đảm cột cũ không nhận nguồn lần hai.

```text
U = lower_causal(ids, through=d)
history = empty_per_sample()
for t in valid_positions:
    X = concat_time(history, U[t])
    states = upper_causal(X, start=d+1, stop=L)
    emit(t, head(states[L].last))
    if has_next(t):
        history.append(mix(U[t], states[s].last, alpha))
```

**Tối ưu đề xuất sau khi có tham chiếu.** Dưới và tới d, giữ K/V thường. Trên d, ở nhịp t+1 dùng prefix cố định 1…t−1, hai query cho W_t và U_{t+1}. Ở mỗi block thay K/V cũ của t rồi nối K/V mới của t+1. Không giữ hai bản t trong cùng attention. Dòng t chỉ đọc tới t. Dòng t+1 đọc tới t+1. Khóa trạng thái theo sample, cửa sổ, chỉ số block hiệu dụng và lượt đệ quy. K/V mỗi loại [B,4,n,32] cho n vị trí, mask [B,1,q,n] so vị trí tuyệt đối key ≤ query và loại padding. Dùng causal mask tường minh với is_causal tắt khi q khác n. Đầu chuỗi chỉ có một hàng mới. Cuối chuỗi không cần sửa token cuối nếu không có byte tiếp theo. Khi tiếp tục từ prefill phải giữ U và V cuối để sửa đúng một lần. Reset khi trượt context theo baseline.

**Phép thử mask đã chạy.** Q bằng 0 có shape [1,1,1,1], K bằng 0 và V = [1,2,9] có shape [1,1,3,1]. Trên torch 2.10.0+cpu, SDPA is_causal=True cho 1,0. Nếu query ở cuối prefix hợp lệ thì kỳ vọng (1+2+9)/3 = 4,0, khớp khi tắt mask trong ví dụ chỉ có quá khứ và hiện tại. Với hai query cần mask có offset để ngăn hàng trước nhìn hàng sau. Baseline dùng ma trận vuông nên phép thử này chỉ cảnh báo cho cache mới.

## Chi phí phân tích

Với T = 128, L = 6, d = 2, mỗi chuỗi có 768 lần xử lý một token qua một block ở GPT. M2 có cache cần $LT+(T-1)(L-d)=1.276$ lần nếu tái tính đủ phần trên, tăng 66,15% theo số lượt. Không cache theo pseudocode cần $dT+(L-d)T(T+1)/2=33.280$ lượt. Tổng chi phí attention của phần trên khi tính lại mọi prefix tăng theo tổng bình phương độ dài. Chỉ dùng đường này với chuỗi ngắn khi kiểm đúng. Chưa tính head, chuẩn hóa, hiệu quả kernel, bộ nhớ hoặc BPTT vào tỷ số trên.

K/V FP32 lưu đủ 128 vị trí tốn $2BLT\times128\times4$ byte, tương đương 0,75 MiB khi B = 1, L = 6. Cặp U,V cuối thêm 1 KiB mỗi sample. Cache ghi đè không cần hai bản toàn lịch sử khi suy luận. Trong train phải giữ đồ thị, tránh ghi đè in-place. RAM đỉnh phải đo lại. Chi phí prefill, decode trước trượt và decode sau trượt cần ba phép đo riêng.
