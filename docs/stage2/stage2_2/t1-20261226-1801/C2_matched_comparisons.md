# II.2 · C2 · PASS

2026-12-26T18:33:46+07:00 → 2026-12-26T18:35:14+07:00 · 88.063 s. Ngoài đồng hồ huấn luyện T1.

## Mục tiêu, đầu vào, tiêu chí, lệnh dự kiến và rủi ro

Dùng các điểm hợp lệ và I.5, chạy python -m t1_analysis.compare. Ghép cùng seed và mốc, Δ dương có lợi, báo mean/SD/min/max, đường học và chi phí. Không suy số đo thiếu. Kiểm các đơn vị, phân biệt mean PPL và chuyển đổi BPB, không đồng nhất timing khác giao thức.


## Thực hiện và bằng chứng

- `python -m t1_analysis.compare` · exit 0 · [log](logs/C2_1.log)

Cập nhật [tiến độ](progress.md), báo cáo này và [manifest kèm SHA-256](experiment_manifest.json).

## Kết luận từng phép so

Đã tạo t1_analysis/compare.py, [từng điểm](metrics/curves.csv), [trung bình](metrics/means.csv), [từng cặp](metrics/pairs.csv), [thống kê](metrics/comparisons.json) và hình dưới. Kiểm công thức PPL, ba seed, thứ tự cặp và quan sát hình sau xuất đều PASS. Phân tích CPU offline, 0 update. Không nội suy. Δ = đối chứng − M1.

| Cặp bước M1 / đối chứng | Δ42 | Δ43 | Δ44 | Mean ± SD | Min / max |
|---|---:|---:|---:|---:|---:|
| 4.000 / GPT 2 4.000 | −0,1704 | −0,1342 | −0,0915 | −0,1320 ± 0,0395 | −0,1704 / −0,0915 |
| 4.000 / GPT 6 4.000 | −0,0848 | −0,0535 | −0,0095 | −0,0493 ± 0,0379 | −0,0848 / −0,0095 |
| 400 / GPT 2 1.147 | −0,2985 | −0,2542 | −0,2956 | −0,2827 ± 0,0248 | −0,2985 / −0,2542 |
| 1.000 / GPT 2 2.867 | −0,5591 | −0,4301 | −0,5567 | −0,5153 ± 0,0738 | −0,5591 / −0,4301 |
| 1.300 / GPT 2 3.727 | −0,5530 | −0,5181 | −0,5492 | −0,5401 ± 0,0192 | −0,5530 / −0,5181 |

Primary không đạt +0,02 BPB. Không có seed cải thiện ở năm phép so này. Tại 1.000 bước cùng token M1 đạt 3,4128 so với GPT 2 là 3,4288, chênh lệch thuận lợi tạm thời không giữ đến 4.000. Ba seed chỉ thăm dò. Mean PPL riêng tại 4.000 của GPT 2 / GPT 6 / M1 là 6,7739 / 7,1739 / 7,4253. M1 có 443.648 tham số, giảm 63,99% so với GPT 6 (1.232.128), cùng 17,3141 TFLOP train ước tính mỗi seed. GPT 2 chỉ 6,0398 TFLOP, 4.000 bước là checkpoint gần nhất với mục tiêu 11.466,67 nhưng thiếu 65,12%. Không có kết luận matched compute ở endpoint. Ba cặp phụ là point ghi trực tiếp không có trọng số riêng, lệch chi phí lần lượt +0,0291%, +0,0116%, +0,0089%.

Số giây train trung bình quan sát lần lượt 151,32 / 414,97 / 400,05. I.5 đo cả đoạn, M1 cộng từng bước có đo cập nhật tham số, điều kiện máy có thể đổi. Không xếp hạng tốc độ. FP32 M1 trọng số 1,69 MiB, moment 3,38 MiB, gradient 1,69 MiB. Activation tăng theo sáu lượt. Peak tiến trình gồm runtime và probe. Không có bằng chứng về latency inference, Pareto hay reasoning.

![Đường học và ngân sách](figures/comparison.png)

Tiếp theo C3.

**Gate C2 · PASS**
