# Danh mục checkpoint GPT

Đã đối chiếu SHA-256 của 136/136 tệp .pt (1.299 GiB). Điểm validation lấy từ kết quả đã lưu. [Bảng CSV](index.csv) có đường dẫn từ thư mục dự án, cấu hình, số token, loss, perplexity và checksum.

Giai đoạn I chỉ lưu trọng số và metadata. I.5 lưu thêm AdamW, RNG và sampler. Mốc 0 là trọng số khởi tạo. B có 96 tệp, C bổ sung 24 tệp. Hai ô C với LR 0,001 dùng lại B seed 42 bước 1.000. Các điểm đo phụ theo FLOPs không có checkpoint riêng.

## Mốc chính B ở bước 4.000

Mỗi ô là bits/byte validation và liên kết tải checkpoint. SD là độ lệch chuẩn mẫu.

| Block | Seed 42 | Seed 43 | Seed 44 | Trung bình ± SD |
|---|---|---|---|---|
| 2 | [2.7562](../../runs/phase1_5/calibration/B-d2-s42-lr10/step-4000.pt) | [2.7741](../../runs/phase1_5/calibration/B-d2-s43-lr10/step-4000.pt) | [2.7496](../../runs/phase1_5/calibration/B-d2-s44-lr10/step-4000.pt) | 2.7600 ± 0.0127 |
| 4 | [2.8326](../../runs/phase1_5/calibration/B-d4-s42-lr10/step-4000.pt) | [2.8828](../../runs/phase1_5/calibration/B-d4-s43-lr10/step-4000.pt) | [2.7881](../../runs/phase1_5/calibration/B-d4-s44-lr10/step-4000.pt) | 2.8345 ± 0.0474 |
| 6 | [2.8418](../../runs/phase1_5/calibration/B-d6-s42-lr10/step-4000.pt) | [2.8548](../../runs/phase1_5/calibration/B-d6-s43-lr10/step-4000.pt) | [2.8316](../../runs/phase1_5/calibration/B-d6-s44-lr10/step-4000.pt) | 2.8427 ± 0.0116 |
| 8 | [2.8134](../../runs/phase1_5/calibration/B-d8-s42-lr10/step-4000.pt) | [2.8059](../../runs/phase1_5/calibration/B-d8-s43-lr10/step-4000.pt) | [2.7781](../../runs/phase1_5/calibration/B-d8-s44-lr10/step-4000.pt) | 2.7991 ± 0.0186 |

## I.5 B · Theo ngân sách

| Block | Seed | LR | Bước | Bits/byte | Perplexity | Tệp |
|---|---|---|---|---|---|---|
| 2 | 42 | 0.001 | 0 | 7.93374 | 244.5086 | [runs/phase1_5/calibration/B-d2-s42-lr10/step-0.pt](../../runs/phase1_5/calibration/B-d2-s42-lr10/step-0.pt) |
| 2 | 42 | 0.001 | 100 | 3.76857 | 13.6286 | [runs/phase1_5/calibration/B-d2-s42-lr10/step-100.pt](../../runs/phase1_5/calibration/B-d2-s42-lr10/step-100.pt) |
| 2 | 42 | 0.001 | 200 | 3.66887 | 12.7186 | [runs/phase1_5/calibration/B-d2-s42-lr10/step-200.pt](../../runs/phase1_5/calibration/B-d2-s42-lr10/step-200.pt) |
| 2 | 42 | 0.001 | 300 | 3.60449 | 12.1636 | [runs/phase1_5/calibration/B-d2-s42-lr10/step-300.pt](../../runs/phase1_5/calibration/B-d2-s42-lr10/step-300.pt) |
| 2 | 42 | 0.001 | 400 | 3.56740 | 11.8548 | [runs/phase1_5/calibration/B-d2-s42-lr10/step-400.pt](../../runs/phase1_5/calibration/B-d2-s42-lr10/step-400.pt) |
| 2 | 42 | 0.001 | 1000 | 3.43450 | 10.8115 | [runs/phase1_5/calibration/B-d2-s42-lr10/step-1000.pt](../../runs/phase1_5/calibration/B-d2-s42-lr10/step-1000.pt) |
| 2 | 42 | 0.001 | 2000 | 3.08214 | 8.4687 | [runs/phase1_5/calibration/B-d2-s42-lr10/step-2000.pt](../../runs/phase1_5/calibration/B-d2-s42-lr10/step-2000.pt) |
| 2 | 42 | 0.001 | 4000 | 2.75618 | 6.7560 | [runs/phase1_5/calibration/B-d2-s42-lr10/step-4000.pt](../../runs/phase1_5/calibration/B-d2-s42-lr10/step-4000.pt) |
| 2 | 43 | 0.001 | 0 | 7.98794 | 253.8697 | [runs/phase1_5/calibration/B-d2-s43-lr10/step-0.pt](../../runs/phase1_5/calibration/B-d2-s43-lr10/step-0.pt) |
| 2 | 43 | 0.001 | 100 | 3.75003 | 13.4546 | [runs/phase1_5/calibration/B-d2-s43-lr10/step-100.pt](../../runs/phase1_5/calibration/B-d2-s43-lr10/step-100.pt) |
| 2 | 43 | 0.001 | 200 | 3.65997 | 12.6404 | [runs/phase1_5/calibration/B-d2-s43-lr10/step-200.pt](../../runs/phase1_5/calibration/B-d2-s43-lr10/step-200.pt) |
| 2 | 43 | 0.001 | 300 | 3.60153 | 12.1386 | [runs/phase1_5/calibration/B-d2-s43-lr10/step-300.pt](../../runs/phase1_5/calibration/B-d2-s43-lr10/step-300.pt) |
| 2 | 43 | 0.001 | 400 | 3.58470 | 11.9978 | [runs/phase1_5/calibration/B-d2-s43-lr10/step-400.pt](../../runs/phase1_5/calibration/B-d2-s43-lr10/step-400.pt) |
| 2 | 43 | 0.001 | 1000 | 3.41015 | 10.6306 | [runs/phase1_5/calibration/B-d2-s43-lr10/step-1000.pt](../../runs/phase1_5/calibration/B-d2-s43-lr10/step-1000.pt) |
| 2 | 43 | 0.001 | 2000 | 3.16049 | 8.9413 | [runs/phase1_5/calibration/B-d2-s43-lr10/step-2000.pt](../../runs/phase1_5/calibration/B-d2-s43-lr10/step-2000.pt) |
| 2 | 43 | 0.001 | 4000 | 2.77408 | 6.8404 | [runs/phase1_5/calibration/B-d2-s43-lr10/step-4000.pt](../../runs/phase1_5/calibration/B-d2-s43-lr10/step-4000.pt) |
| 2 | 44 | 0.001 | 0 | 8.02990 | 261.3610 | [runs/phase1_5/calibration/B-d2-s44-lr10/step-0.pt](../../runs/phase1_5/calibration/B-d2-s44-lr10/step-0.pt) |
| 2 | 44 | 0.001 | 100 | 3.74737 | 13.4298 | [runs/phase1_5/calibration/B-d2-s44-lr10/step-100.pt](../../runs/phase1_5/calibration/B-d2-s44-lr10/step-100.pt) |
| 2 | 44 | 0.001 | 200 | 3.63114 | 12.3903 | [runs/phase1_5/calibration/B-d2-s44-lr10/step-200.pt](../../runs/phase1_5/calibration/B-d2-s44-lr10/step-200.pt) |
| 2 | 44 | 0.001 | 300 | 3.59219 | 12.0602 | [runs/phase1_5/calibration/B-d2-s44-lr10/step-300.pt](../../runs/phase1_5/calibration/B-d2-s44-lr10/step-300.pt) |
| 2 | 44 | 0.001 | 400 | 3.58471 | 11.9979 | [runs/phase1_5/calibration/B-d2-s44-lr10/step-400.pt](../../runs/phase1_5/calibration/B-d2-s44-lr10/step-400.pt) |
| 2 | 44 | 0.001 | 1000 | 3.44163 | 10.8651 | [runs/phase1_5/calibration/B-d2-s44-lr10/step-1000.pt](../../runs/phase1_5/calibration/B-d2-s44-lr10/step-1000.pt) |
| 2 | 44 | 0.001 | 2000 | 3.08586 | 8.4906 | [runs/phase1_5/calibration/B-d2-s44-lr10/step-2000.pt](../../runs/phase1_5/calibration/B-d2-s44-lr10/step-2000.pt) |
| 2 | 44 | 0.001 | 4000 | 2.74962 | 6.7254 | [runs/phase1_5/calibration/B-d2-s44-lr10/step-4000.pt](../../runs/phase1_5/calibration/B-d2-s44-lr10/step-4000.pt) |
| 4 | 42 | 0.001 | 0 | 7.97012 | 250.7533 | [runs/phase1_5/calibration/B-d4-s42-lr10/step-0.pt](../../runs/phase1_5/calibration/B-d4-s42-lr10/step-0.pt) |
| 4 | 42 | 0.001 | 100 | 3.83823 | 14.3028 | [runs/phase1_5/calibration/B-d4-s42-lr10/step-100.pt](../../runs/phase1_5/calibration/B-d4-s42-lr10/step-100.pt) |
| 4 | 42 | 0.001 | 200 | 3.67680 | 12.7887 | [runs/phase1_5/calibration/B-d4-s42-lr10/step-200.pt](../../runs/phase1_5/calibration/B-d4-s42-lr10/step-200.pt) |
| 4 | 42 | 0.001 | 300 | 3.62243 | 12.3158 | [runs/phase1_5/calibration/B-d4-s42-lr10/step-300.pt](../../runs/phase1_5/calibration/B-d4-s42-lr10/step-300.pt) |
| 4 | 42 | 0.001 | 400 | 3.57694 | 11.9335 | [runs/phase1_5/calibration/B-d4-s42-lr10/step-400.pt](../../runs/phase1_5/calibration/B-d4-s42-lr10/step-400.pt) |
| 4 | 42 | 0.001 | 1000 | 3.39064 | 10.4878 | [runs/phase1_5/calibration/B-d4-s42-lr10/step-1000.pt](../../runs/phase1_5/calibration/B-d4-s42-lr10/step-1000.pt) |
| 4 | 42 | 0.001 | 2000 | 3.12115 | 8.7008 | [runs/phase1_5/calibration/B-d4-s42-lr10/step-2000.pt](../../runs/phase1_5/calibration/B-d4-s42-lr10/step-2000.pt) |
| 4 | 42 | 0.001 | 4000 | 2.83262 | 7.1237 | [runs/phase1_5/calibration/B-d4-s42-lr10/step-4000.pt](../../runs/phase1_5/calibration/B-d4-s42-lr10/step-4000.pt) |
| 4 | 43 | 0.001 | 0 | 8.03433 | 262.1649 | [runs/phase1_5/calibration/B-d4-s43-lr10/step-0.pt](../../runs/phase1_5/calibration/B-d4-s43-lr10/step-0.pt) |
| 4 | 43 | 0.001 | 100 | 3.76196 | 13.5664 | [runs/phase1_5/calibration/B-d4-s43-lr10/step-100.pt](../../runs/phase1_5/calibration/B-d4-s43-lr10/step-100.pt) |
| 4 | 43 | 0.001 | 200 | 3.67020 | 12.7304 | [runs/phase1_5/calibration/B-d4-s43-lr10/step-200.pt](../../runs/phase1_5/calibration/B-d4-s43-lr10/step-200.pt) |
| 4 | 43 | 0.001 | 300 | 3.60468 | 12.1651 | [runs/phase1_5/calibration/B-d4-s43-lr10/step-300.pt](../../runs/phase1_5/calibration/B-d4-s43-lr10/step-300.pt) |
| 4 | 43 | 0.001 | 400 | 3.59439 | 12.0787 | [runs/phase1_5/calibration/B-d4-s43-lr10/step-400.pt](../../runs/phase1_5/calibration/B-d4-s43-lr10/step-400.pt) |
| 4 | 43 | 0.001 | 1000 | 3.37447 | 10.3709 | [runs/phase1_5/calibration/B-d4-s43-lr10/step-1000.pt](../../runs/phase1_5/calibration/B-d4-s43-lr10/step-1000.pt) |
| 4 | 43 | 0.001 | 2000 | 3.17043 | 9.0031 | [runs/phase1_5/calibration/B-d4-s43-lr10/step-2000.pt](../../runs/phase1_5/calibration/B-d4-s43-lr10/step-2000.pt) |
| 4 | 43 | 0.001 | 4000 | 2.88279 | 7.3757 | [runs/phase1_5/calibration/B-d4-s43-lr10/step-4000.pt](../../runs/phase1_5/calibration/B-d4-s43-lr10/step-4000.pt) |
| 4 | 44 | 0.001 | 0 | 8.02772 | 260.9656 | [runs/phase1_5/calibration/B-d4-s44-lr10/step-0.pt](../../runs/phase1_5/calibration/B-d4-s44-lr10/step-0.pt) |
| 4 | 44 | 0.001 | 100 | 3.77817 | 13.7196 | [runs/phase1_5/calibration/B-d4-s44-lr10/step-100.pt](../../runs/phase1_5/calibration/B-d4-s44-lr10/step-100.pt) |
| 4 | 44 | 0.001 | 200 | 3.65665 | 12.6114 | [runs/phase1_5/calibration/B-d4-s44-lr10/step-200.pt](../../runs/phase1_5/calibration/B-d4-s44-lr10/step-200.pt) |
| 4 | 44 | 0.001 | 300 | 3.61466 | 12.2495 | [runs/phase1_5/calibration/B-d4-s44-lr10/step-300.pt](../../runs/phase1_5/calibration/B-d4-s44-lr10/step-300.pt) |
| 4 | 44 | 0.001 | 400 | 3.60493 | 12.1673 | [runs/phase1_5/calibration/B-d4-s44-lr10/step-400.pt](../../runs/phase1_5/calibration/B-d4-s44-lr10/step-400.pt) |
| 4 | 44 | 0.001 | 1000 | 3.40952 | 10.6259 | [runs/phase1_5/calibration/B-d4-s44-lr10/step-1000.pt](../../runs/phase1_5/calibration/B-d4-s44-lr10/step-1000.pt) |
| 4 | 44 | 0.001 | 2000 | 3.12466 | 8.7220 | [runs/phase1_5/calibration/B-d4-s44-lr10/step-2000.pt](../../runs/phase1_5/calibration/B-d4-s44-lr10/step-2000.pt) |
| 4 | 44 | 0.001 | 4000 | 2.78813 | 6.9073 | [runs/phase1_5/calibration/B-d4-s44-lr10/step-4000.pt](../../runs/phase1_5/calibration/B-d4-s44-lr10/step-4000.pt) |
| 6 | 42 | 0.001 | 0 | 8.03476 | 262.2424 | [runs/phase1_5/calibration/B-d6-s42-lr10/step-0.pt](../../runs/phase1_5/calibration/B-d6-s42-lr10/step-0.pt) |
| 6 | 42 | 0.001 | 100 | 3.86172 | 14.5376 | [runs/phase1_5/calibration/B-d6-s42-lr10/step-100.pt](../../runs/phase1_5/calibration/B-d6-s42-lr10/step-100.pt) |
| 6 | 42 | 0.001 | 200 | 3.69862 | 12.9836 | [runs/phase1_5/calibration/B-d6-s42-lr10/step-200.pt](../../runs/phase1_5/calibration/B-d6-s42-lr10/step-200.pt) |
| 6 | 42 | 0.001 | 300 | 3.64145 | 12.4792 | [runs/phase1_5/calibration/B-d6-s42-lr10/step-300.pt](../../runs/phase1_5/calibration/B-d6-s42-lr10/step-300.pt) |
| 6 | 42 | 0.001 | 400 | 3.58936 | 12.0366 | [runs/phase1_5/calibration/B-d6-s42-lr10/step-400.pt](../../runs/phase1_5/calibration/B-d6-s42-lr10/step-400.pt) |
| 6 | 42 | 0.001 | 1000 | 3.35851 | 10.2568 | [runs/phase1_5/calibration/B-d6-s42-lr10/step-1000.pt](../../runs/phase1_5/calibration/B-d6-s42-lr10/step-1000.pt) |
| 6 | 42 | 0.001 | 2000 | 3.09444 | 8.5412 | [runs/phase1_5/calibration/B-d6-s42-lr10/step-2000.pt](../../runs/phase1_5/calibration/B-d6-s42-lr10/step-2000.pt) |
| 6 | 42 | 0.001 | 4000 | 2.84179 | 7.1691 | [runs/phase1_5/calibration/B-d6-s42-lr10/step-4000.pt](../../runs/phase1_5/calibration/B-d6-s42-lr10/step-4000.pt) |
| 6 | 43 | 0.001 | 0 | 8.00710 | 257.2639 | [runs/phase1_5/calibration/B-d6-s43-lr10/step-0.pt](../../runs/phase1_5/calibration/B-d6-s43-lr10/step-0.pt) |
| 6 | 43 | 0.001 | 100 | 3.76921 | 13.6347 | [runs/phase1_5/calibration/B-d6-s43-lr10/step-100.pt](../../runs/phase1_5/calibration/B-d6-s43-lr10/step-100.pt) |
| 6 | 43 | 0.001 | 200 | 3.69984 | 12.9946 | [runs/phase1_5/calibration/B-d6-s43-lr10/step-200.pt](../../runs/phase1_5/calibration/B-d6-s43-lr10/step-200.pt) |
| 6 | 43 | 0.001 | 300 | 3.62159 | 12.3085 | [runs/phase1_5/calibration/B-d6-s43-lr10/step-300.pt](../../runs/phase1_5/calibration/B-d6-s43-lr10/step-300.pt) |
| 6 | 43 | 0.001 | 400 | 3.61210 | 12.2278 | [runs/phase1_5/calibration/B-d6-s43-lr10/step-400.pt](../../runs/phase1_5/calibration/B-d6-s43-lr10/step-400.pt) |
| 6 | 43 | 0.001 | 1000 | 3.40636 | 10.6027 | [runs/phase1_5/calibration/B-d6-s43-lr10/step-1000.pt](../../runs/phase1_5/calibration/B-d6-s43-lr10/step-1000.pt) |
| 6 | 43 | 0.001 | 2000 | 3.13358 | 8.7761 | [runs/phase1_5/calibration/B-d6-s43-lr10/step-2000.pt](../../runs/phase1_5/calibration/B-d6-s43-lr10/step-2000.pt) |
| 6 | 43 | 0.001 | 4000 | 2.85480 | 7.2340 | [runs/phase1_5/calibration/B-d6-s43-lr10/step-4000.pt](../../runs/phase1_5/calibration/B-d6-s43-lr10/step-4000.pt) |
| 6 | 44 | 0.001 | 0 | 7.99111 | 254.4267 | [runs/phase1_5/calibration/B-d6-s44-lr10/step-0.pt](../../runs/phase1_5/calibration/B-d6-s44-lr10/step-0.pt) |
| 6 | 44 | 0.001 | 100 | 3.80651 | 13.9918 | [runs/phase1_5/calibration/B-d6-s44-lr10/step-100.pt](../../runs/phase1_5/calibration/B-d6-s44-lr10/step-100.pt) |
| 6 | 44 | 0.001 | 200 | 3.67225 | 12.7485 | [runs/phase1_5/calibration/B-d6-s44-lr10/step-200.pt](../../runs/phase1_5/calibration/B-d6-s44-lr10/step-200.pt) |
| 6 | 44 | 0.001 | 300 | 3.62141 | 12.3070 | [runs/phase1_5/calibration/B-d6-s44-lr10/step-300.pt](../../runs/phase1_5/calibration/B-d6-s44-lr10/step-300.pt) |
| 6 | 44 | 0.001 | 400 | 3.59105 | 12.0508 | [runs/phase1_5/calibration/B-d6-s44-lr10/step-400.pt](../../runs/phase1_5/calibration/B-d6-s44-lr10/step-400.pt) |
| 6 | 44 | 0.001 | 1000 | 3.36628 | 10.3122 | [runs/phase1_5/calibration/B-d6-s44-lr10/step-1000.pt](../../runs/phase1_5/calibration/B-d6-s44-lr10/step-1000.pt) |
| 6 | 44 | 0.001 | 2000 | 3.07926 | 8.4518 | [runs/phase1_5/calibration/B-d6-s44-lr10/step-2000.pt](../../runs/phase1_5/calibration/B-d6-s44-lr10/step-2000.pt) |
| 6 | 44 | 0.001 | 4000 | 2.83162 | 7.1187 | [runs/phase1_5/calibration/B-d6-s44-lr10/step-4000.pt](../../runs/phase1_5/calibration/B-d6-s44-lr10/step-4000.pt) |
| 8 | 42 | 0.001 | 0 | 8.02002 | 259.5779 | [runs/phase1_5/calibration/B-d8-s42-lr10/step-0.pt](../../runs/phase1_5/calibration/B-d8-s42-lr10/step-0.pt) |
| 8 | 42 | 0.001 | 100 | 3.84219 | 14.3422 | [runs/phase1_5/calibration/B-d8-s42-lr10/step-100.pt](../../runs/phase1_5/calibration/B-d8-s42-lr10/step-100.pt) |
| 8 | 42 | 0.001 | 200 | 3.71258 | 13.1099 | [runs/phase1_5/calibration/B-d8-s42-lr10/step-200.pt](../../runs/phase1_5/calibration/B-d8-s42-lr10/step-200.pt) |
| 8 | 42 | 0.001 | 300 | 3.67412 | 12.7650 | [runs/phase1_5/calibration/B-d8-s42-lr10/step-300.pt](../../runs/phase1_5/calibration/B-d8-s42-lr10/step-300.pt) |
| 8 | 42 | 0.001 | 400 | 3.60647 | 12.1802 | [runs/phase1_5/calibration/B-d8-s42-lr10/step-400.pt](../../runs/phase1_5/calibration/B-d8-s42-lr10/step-400.pt) |
| 8 | 42 | 0.001 | 1000 | 3.33276 | 10.0753 | [runs/phase1_5/calibration/B-d8-s42-lr10/step-1000.pt](../../runs/phase1_5/calibration/B-d8-s42-lr10/step-1000.pt) |
| 8 | 42 | 0.001 | 2000 | 3.04846 | 8.2733 | [runs/phase1_5/calibration/B-d8-s42-lr10/step-2000.pt](../../runs/phase1_5/calibration/B-d8-s42-lr10/step-2000.pt) |
| 8 | 42 | 0.001 | 4000 | 2.81337 | 7.0292 | [runs/phase1_5/calibration/B-d8-s42-lr10/step-4000.pt](../../runs/phase1_5/calibration/B-d8-s42-lr10/step-4000.pt) |
| 8 | 43 | 0.001 | 0 | 8.00643 | 257.1441 | [runs/phase1_5/calibration/B-d8-s43-lr10/step-0.pt](../../runs/phase1_5/calibration/B-d8-s43-lr10/step-0.pt) |
| 8 | 43 | 0.001 | 100 | 3.78775 | 13.8111 | [runs/phase1_5/calibration/B-d8-s43-lr10/step-100.pt](../../runs/phase1_5/calibration/B-d8-s43-lr10/step-100.pt) |
| 8 | 43 | 0.001 | 200 | 3.69917 | 12.9885 | [runs/phase1_5/calibration/B-d8-s43-lr10/step-200.pt](../../runs/phase1_5/calibration/B-d8-s43-lr10/step-200.pt) |
| 8 | 43 | 0.001 | 300 | 3.63526 | 12.4257 | [runs/phase1_5/calibration/B-d8-s43-lr10/step-300.pt](../../runs/phase1_5/calibration/B-d8-s43-lr10/step-300.pt) |
| 8 | 43 | 0.001 | 400 | 3.60053 | 12.1302 | [runs/phase1_5/calibration/B-d8-s43-lr10/step-400.pt](../../runs/phase1_5/calibration/B-d8-s43-lr10/step-400.pt) |
| 8 | 43 | 0.001 | 1000 | 3.34306 | 10.1475 | [runs/phase1_5/calibration/B-d8-s43-lr10/step-1000.pt](../../runs/phase1_5/calibration/B-d8-s43-lr10/step-1000.pt) |
| 8 | 43 | 0.001 | 2000 | 3.08187 | 8.4671 | [runs/phase1_5/calibration/B-d8-s43-lr10/step-2000.pt](../../runs/phase1_5/calibration/B-d8-s43-lr10/step-2000.pt) |
| 8 | 43 | 0.001 | 4000 | 2.80593 | 6.9931 | [runs/phase1_5/calibration/B-d8-s43-lr10/step-4000.pt](../../runs/phase1_5/calibration/B-d8-s43-lr10/step-4000.pt) |
| 8 | 44 | 0.001 | 0 | 7.99560 | 255.2201 | [runs/phase1_5/calibration/B-d8-s44-lr10/step-0.pt](../../runs/phase1_5/calibration/B-d8-s44-lr10/step-0.pt) |
| 8 | 44 | 0.001 | 100 | 3.84404 | 14.3606 | [runs/phase1_5/calibration/B-d8-s44-lr10/step-100.pt](../../runs/phase1_5/calibration/B-d8-s44-lr10/step-100.pt) |
| 8 | 44 | 0.001 | 200 | 3.69960 | 12.9924 | [runs/phase1_5/calibration/B-d8-s44-lr10/step-200.pt](../../runs/phase1_5/calibration/B-d8-s44-lr10/step-200.pt) |
| 8 | 44 | 0.001 | 300 | 3.64547 | 12.5140 | [runs/phase1_5/calibration/B-d8-s44-lr10/step-300.pt](../../runs/phase1_5/calibration/B-d8-s44-lr10/step-300.pt) |
| 8 | 44 | 0.001 | 400 | 3.59638 | 12.0954 | [runs/phase1_5/calibration/B-d8-s44-lr10/step-400.pt](../../runs/phase1_5/calibration/B-d8-s44-lr10/step-400.pt) |
| 8 | 44 | 0.001 | 1000 | 3.34145 | 10.1362 | [runs/phase1_5/calibration/B-d8-s44-lr10/step-1000.pt](../../runs/phase1_5/calibration/B-d8-s44-lr10/step-1000.pt) |
| 8 | 44 | 0.001 | 2000 | 3.07495 | 8.4266 | [runs/phase1_5/calibration/B-d8-s44-lr10/step-2000.pt](../../runs/phase1_5/calibration/B-d8-s44-lr10/step-2000.pt) |
| 8 | 44 | 0.001 | 4000 | 2.77812 | 6.8596 | [runs/phase1_5/calibration/B-d8-s44-lr10/step-4000.pt](../../runs/phase1_5/calibration/B-d8-s44-lr10/step-4000.pt) |

## I.5 C · Pilot bổ sung

| Block | Seed | LR | Bước | Bits/byte | Perplexity | Tệp |
|---|---|---|---|---|---|---|
| 2 | 42 | 0.0003 | 0 | 7.93374 | 244.5086 | [runs/phase1_5/calibration/C-d2-s42-lr03/step-0.pt](../../runs/phase1_5/calibration/C-d2-s42-lr03/step-0.pt) |
| 2 | 42 | 0.0003 | 100 | 4.11139 | 17.2843 | [runs/phase1_5/calibration/C-d2-s42-lr03/step-100.pt](../../runs/phase1_5/calibration/C-d2-s42-lr03/step-100.pt) |
| 2 | 42 | 0.0003 | 200 | 3.77953 | 13.7326 | [runs/phase1_5/calibration/C-d2-s42-lr03/step-200.pt](../../runs/phase1_5/calibration/C-d2-s42-lr03/step-200.pt) |
| 2 | 42 | 0.0003 | 300 | 3.68014 | 12.8184 | [runs/phase1_5/calibration/C-d2-s42-lr03/step-300.pt](../../runs/phase1_5/calibration/C-d2-s42-lr03/step-300.pt) |
| 2 | 42 | 0.0003 | 400 | 3.61468 | 12.2497 | [runs/phase1_5/calibration/C-d2-s42-lr03/step-400.pt](../../runs/phase1_5/calibration/C-d2-s42-lr03/step-400.pt) |
| 2 | 42 | 0.0003 | 1000 | 3.53578 | 11.5978 | [runs/phase1_5/calibration/C-d2-s42-lr03/step-1000.pt](../../runs/phase1_5/calibration/C-d2-s42-lr03/step-1000.pt) |
| 2 | 42 | 0.003 | 0 | 7.93374 | 244.5086 | [runs/phase1_5/calibration/C-d2-s42-lr30/step-0.pt](../../runs/phase1_5/calibration/C-d2-s42-lr30/step-0.pt) |
| 2 | 42 | 0.003 | 100 | 4.50096 | 22.6425 | [runs/phase1_5/calibration/C-d2-s42-lr30/step-100.pt](../../runs/phase1_5/calibration/C-d2-s42-lr30/step-100.pt) |
| 2 | 42 | 0.003 | 200 | 3.96083 | 15.5714 | [runs/phase1_5/calibration/C-d2-s42-lr30/step-200.pt](../../runs/phase1_5/calibration/C-d2-s42-lr30/step-200.pt) |
| 2 | 42 | 0.003 | 300 | 3.87184 | 14.6399 | [runs/phase1_5/calibration/C-d2-s42-lr30/step-300.pt](../../runs/phase1_5/calibration/C-d2-s42-lr30/step-300.pt) |
| 2 | 42 | 0.003 | 400 | 3.77618 | 13.7008 | [runs/phase1_5/calibration/C-d2-s42-lr30/step-400.pt](../../runs/phase1_5/calibration/C-d2-s42-lr30/step-400.pt) |
| 2 | 42 | 0.003 | 1000 | 3.63192 | 12.3970 | [runs/phase1_5/calibration/C-d2-s42-lr30/step-1000.pt](../../runs/phase1_5/calibration/C-d2-s42-lr30/step-1000.pt) |
| 6 | 42 | 0.0003 | 0 | 8.03476 | 262.2424 | [runs/phase1_5/calibration/C-d6-s42-lr03/step-0.pt](../../runs/phase1_5/calibration/C-d6-s42-lr03/step-0.pt) |
| 6 | 42 | 0.0003 | 100 | 4.12168 | 17.4080 | [runs/phase1_5/calibration/C-d6-s42-lr03/step-100.pt](../../runs/phase1_5/calibration/C-d6-s42-lr03/step-100.pt) |
| 6 | 42 | 0.0003 | 200 | 3.78863 | 13.8195 | [runs/phase1_5/calibration/C-d6-s42-lr03/step-200.pt](../../runs/phase1_5/calibration/C-d6-s42-lr03/step-200.pt) |
| 6 | 42 | 0.0003 | 300 | 3.69535 | 12.9542 | [runs/phase1_5/calibration/C-d6-s42-lr03/step-300.pt](../../runs/phase1_5/calibration/C-d6-s42-lr03/step-300.pt) |
| 6 | 42 | 0.0003 | 400 | 3.62099 | 12.3035 | [runs/phase1_5/calibration/C-d6-s42-lr03/step-400.pt](../../runs/phase1_5/calibration/C-d6-s42-lr03/step-400.pt) |
| 6 | 42 | 0.0003 | 1000 | 3.50423 | 11.3470 | [runs/phase1_5/calibration/C-d6-s42-lr03/step-1000.pt](../../runs/phase1_5/calibration/C-d6-s42-lr03/step-1000.pt) |
| 6 | 42 | 0.003 | 0 | 8.03476 | 262.2424 | [runs/phase1_5/calibration/C-d6-s42-lr30/step-0.pt](../../runs/phase1_5/calibration/C-d6-s42-lr30/step-0.pt) |
| 6 | 42 | 0.003 | 100 | 4.53505 | 23.1839 | [runs/phase1_5/calibration/C-d6-s42-lr30/step-100.pt](../../runs/phase1_5/calibration/C-d6-s42-lr30/step-100.pt) |
| 6 | 42 | 0.003 | 200 | 4.11333 | 17.3075 | [runs/phase1_5/calibration/C-d6-s42-lr30/step-200.pt](../../runs/phase1_5/calibration/C-d6-s42-lr30/step-200.pt) |
| 6 | 42 | 0.003 | 300 | 3.92484 | 15.1877 | [runs/phase1_5/calibration/C-d6-s42-lr30/step-300.pt](../../runs/phase1_5/calibration/C-d6-s42-lr30/step-300.pt) |
| 6 | 42 | 0.003 | 400 | 3.81090 | 14.0344 | [runs/phase1_5/calibration/C-d6-s42-lr30/step-400.pt](../../runs/phase1_5/calibration/C-d6-s42-lr30/step-400.pt) |
| 6 | 42 | 0.003 | 1000 | 3.64403 | 12.5015 | [runs/phase1_5/calibration/C-d6-s42-lr30/step-1000.pt](../../runs/phase1_5/calibration/C-d6-s42-lr30/step-1000.pt) |

## I · Bản gốc và các lượt tái lập

| Block | Seed | LR | Bước | Bits/byte | Perplexity | Tệp |
|---|---|---|---|---|---|---|
| 2 | 42 | 0.001 | 400 | 3.56740 | 11.8548 | [runs/phase1-scaling/depth2-seed42/model.pt](../../runs/phase1-scaling/depth2-seed42/model.pt) |
| 2 | 43 | 0.001 | 400 | 3.58470 | 11.9978 | [runs/phase1-scaling/depth2-seed43/model.pt](../../runs/phase1-scaling/depth2-seed43/model.pt) |
| 2 | 44 | 0.001 | 400 | 3.58471 | 11.9979 | [runs/phase1-scaling/depth2-seed44/model.pt](../../runs/phase1-scaling/depth2-seed44/model.pt) |
| 4 | 42 | 0.001 | 400 | 3.57694 | 11.9335 | [runs/phase1-scaling/depth4-seed42/model.pt](../../runs/phase1-scaling/depth4-seed42/model.pt) |
| 4 | 43 | 0.001 | 400 | 3.59439 | 12.0787 | [runs/phase1-scaling/depth4-seed43/model.pt](../../runs/phase1-scaling/depth4-seed43/model.pt) |
| 4 | 44 | 0.001 | 400 | 3.60493 | 12.1673 | [runs/phase1-scaling/depth4-seed44/model.pt](../../runs/phase1-scaling/depth4-seed44/model.pt) |
| 6 | 42 | 0.001 | 400 | 3.58936 | 12.0366 | [runs/phase1-scaling/depth6-seed42/model.pt](../../runs/phase1-scaling/depth6-seed42/model.pt) |
| 6 | 42 | 0.001 | 400 | 3.58936 | 12.0366 | [runs/phase1-seed42/model.pt](../../runs/phase1-seed42/model.pt) |
| 6 | 42 | 0.001 | 400 | 3.58936 | 12.0366 | [runs/replay-seed42/model.pt](../../runs/replay-seed42/model.pt) |
| 6 | 43 | 0.001 | 400 | 3.61210 | 12.2278 | [runs/phase1-scaling/depth6-seed43/model.pt](../../runs/phase1-scaling/depth6-seed43/model.pt) |
| 6 | 43 | 0.001 | 400 | 3.61210 | 12.2278 | [runs/phase1-study/seed43/model.pt](../../runs/phase1-study/seed43/model.pt) |
| 6 | 44 | 0.001 | 400 | 3.59105 | 12.0508 | [runs/phase1-scaling/depth6-seed44/model.pt](../../runs/phase1-scaling/depth6-seed44/model.pt) |
| 6 | 44 | 0.001 | 400 | 3.59105 | 12.0508 | [runs/phase1-study/seed44/model.pt](../../runs/phase1-study/seed44/model.pt) |
| 8 | 42 | 0.001 | 400 | 3.60647 | 12.1802 | [runs/phase1-scaling/depth8-seed42/model.pt](../../runs/phase1-scaling/depth8-seed42/model.pt) |
| 8 | 43 | 0.001 | 400 | 3.60053 | 12.1302 | [runs/phase1-scaling/depth8-seed43/model.pt](../../runs/phase1-scaling/depth8-seed43/model.pt) |
| 8 | 44 | 0.001 | 400 | 3.59638 | 12.0954 | [runs/phase1-scaling/depth8-seed44/model.pt](../../runs/phase1-scaling/depth8-seed44/model.pt) |

## Sử dụng

Giải nén gói vào thư mục trống để giữ cấu trúc đường dẫn. Dùng mã và cấu hình tương ứng trong dự án. Giai đoạn I dùng gpt_baseline.experiment.load_checkpoint. I.5 dùng phase1_5.engine.checked với cấu hình từ phase1_5.protocol.matrix và tệp JSON cùng tên đặt cạnh tệp .pt. Muốn khôi phục trạng thái huấn luyện, dùng Trainer.restore trên trainer mới. Không ghi đè bản gốc.

Kiểm kê bằng Python pathlib, hashlib, csv và zipfile. Không chạy lại huấn luyện hoặc chấm test. Số tệp không phải số mô hình độc lập.
