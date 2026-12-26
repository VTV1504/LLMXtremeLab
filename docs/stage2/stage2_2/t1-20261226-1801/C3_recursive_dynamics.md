# II.2 · C3 · PASS

2026-12-26T18:35:14+07:00 → 2026-12-26T18:36:29+07:00 · 74.407 s. Ngoài đồng hồ huấn luyện T1.

## Mục tiêu, đầu vào, tiêu chí, lệnh dự kiến và rủi ro

Đọc probe trên 512 nhãn validation cố định và log từng bước. Dùng python -m t1_analysis.dynamics. Yêu cầu đối chiếu từng seed và lần gọi W1/W2, norm, cosine, δ, BPB, clipping, alignment và phần bỏ qua. Không gộp fixture II.1. Rủi ro suy diễn hội tụ từ cosine hoặc suy luận từ head chỉ huấn luyện vòng cuối.


## Thực hiện và bằng chứng

- `python -m t1_analysis.dynamics` · exit 0 · [log](logs/C3_1.log)

Cập nhật [tiến độ](progress.md), báo cáo này và [manifest kèm SHA-256](experiment_manifest.json).

## Quan sát

Đã tạo t1_analysis/dynamics.py, [trạng thái từng seed](metrics/states.csv), [trung bình](metrics/states_mean.csv), [gradient từng lượt](metrics/gradient.csv), [thống kê train](metrics/training.csv). PASS 36 chuyển trạng thái và 12 hàng gradient theo block, 0 SKIP. Probe tốn 1,201 s trong T1. Phân tích offline không cập nhật model. Trên cùng 512 nhãn validation đầu, 4 cửa sổ 128, norm theo chiều cuối và trung bình theo vị trí, không gộp fixture II.1.

| Bước | BPB H1 / H2 / H3 | Norm ra 1 / 2 / 3 | Norm thay đổi 1 / 2 / 3 |
|---:|---|---|---|
| 0 | 7,974 / 7,995 / 8,004 | 0,54 / 0,88 / 1,26 | 0,44 / 0,46 / 0,47 |
| 400 | 4,085 / 3,903 / 3,881 | 18,44 / 29,47 / 39,75 | 18,31 / 12,85 / 11,74 |
| 2.000 | 3,702 / 3,462 / 3,413 | 30,23 / 41,82 / 56,03 | 30,13 / 15,41 / 16,82 |
| 4.000 | 3,463 / 3,185 / 3,125 | 24,50 / 33,35 / 44,41 | 24,40 / 12,75 / 13,63 |

Sau train, cosine tăng 0,108 → 0,950 → 0,978 và thay đổi tương đối giảm 23,066 → 0,516 → 0,396. Từ vòng 2 sang 3, norm thay đổi tuyệt đối tăng ở cả ba seed. Residual stream lớn hơn phù hợp với hiện tượng cosine cao, chưa chứng minh hội tụ. Head cuối đọc ở H3 cho BPB thấp hơn H2 trung bình 0,0602 và H2 thấp hơn H1 khoảng 0,2783. Lợi ích biên giảm, không thấy đảo chiều ở cả ba seed tại 4.000. Head chỉ học từ H3, không thể suy ra hiệu quả nếu train R=2, reasoning hay overthinking. Không dùng BPB probe làm endpoint.

| Seed | Alignment W1 / W2 ban đầu | W1 / W2 cuối | Cosine W1 12 / 13 / 23 cuối | Norm median / P95 train | Tỷ lệ clip |
|---|---|---|---|---|---:|
| 42 | 0,797 / 0,846 | 0,775 / 0,806 | 0,034 / 0,023 / 0,653 | 1,136 / 1,381 | 77,725% |
| 43 | 0,756 / 0,820 | 0,754 / 0,799 | 0,015 / 0,005 / 0,562 | 1,127 / 1,359 | 79,925% |
| 44 | 0,774 / 0,827 | 0,791 / 0,836 | 0,046 / 0,035 / 0,747 | 1,172 / 1,428 | 80,250% |

W1 có alignment thấp hơn W2 ở 3/3 seed trước và sau train. Sau train, gradient W1 lượt 1 lớn hơn rõ rệt so với hai lượt sau, gần trực giao. W2 cân bằng hơn, cosine 13 khoảng 0,232–0,293. Sai số tổng gradient tối đa 7,45 × 10⁻⁹. Không có cặp âm trong các probe này. Tỷ lệ clip 9.516/12.000 = 79,30%, cả 300 bước cuối khi lấy 100/seed đều vượt 1. Các đỉnh 10,33 / 30,12 / 390,03 ở bước 28 / 27 / 37. Không NaN/Inf. Đỉnh ngắn không đủ chứng minh explosion. Mẫu nhỏ và hai mốc gradient không cho phép gán nguyên nhân thất bại cho clipping hay sharing. Đề xuất kiểm tra R và initialization riêng sau duyệt, giữ ghép compute. Chuyển C4.

![Các vòng](figures/dynamics.png)

**Gate C3 · PASS**
