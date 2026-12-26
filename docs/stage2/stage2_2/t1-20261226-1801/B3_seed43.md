# II.2 · B3 · PASS

2026-12-26T18:18:32+07:00 → 2026-12-26T18:25:33+07:00 · 420.453 s. T1 đã dùng 865.80 s, còn 1234.20 s.

## Mục tiêu, đầu vào, tiêu chí, lệnh dự kiến và rủi ro

Mục tiêu train seed 43 từ đầu. Đầu vào lock T1 và snapshot. Lệnh dự kiến python -m t1.run --worker B3. Yêu cầu đủ thời gian và tài nguyên, đúng hash và số mốc theo protocol, không mất hữu hạn. Rủi ro gồm chậm CPU, lỗi ghi đĩa, sai stream. Dừng an toàn nếu thiếu ngân sách.


## Thực hiện và bằng chứng

- `python -u -m t1.run --worker B3` · exit 0 · [log](logs/B3_1.log)

Cập nhật [tiến độ](progress.md), báo cáo này và [manifest kèm SHA-256](experiment_manifest.json).

PASS chín bundle, receipt, hash stream và 55.769 nhãn/mốc. Không cập nhật cấu hình. Đã tạo runs/stage2_2/t1-20261226-1801/seed43 gồm steps.jsonl, summary.json, point và bundle. Thời gian giây {'train': 392.52900000009686, 'cpu': 1545.125, 'evaluation': 15.60999999998603, 'probes': 0.38899999985005707, 'checkpoint': 1.8600000002188608}, tài nguyên byte {'ram': 9347706880, 'disk': 92995952640, 'peak': 385298432}. Số liệu validation, chưa suy luận về reasoning.

| Bước | Nhãn | BPB | PPL | Train s |
|---:|---:|---:|---:|---:|
| 0 | 0 | 8.051799 | 265.35858 | 0.00 |
| 100 | 51200 | 3.846612 | 14.38618 | 9.50 |
| 200 | 102400 | 3.721751 | 13.19346 | 20.59 |
| 300 | 153600 | 3.654319 | 12.59098 | 32.34 |
| 400 | 204800 | 3.621077 | 12.30418 | 42.63 |
| 1000 | 512000 | 3.385124 | 10.44777 | 100.76 |
| 1300 | 665600 | 3.318982 | 9.97960 | 130.47 |
| 2000 | 1024000 | 3.182850 | 9.08099 | 198.26 |
| 4000 | 2048000 | 2.908314 | 7.50741 | 392.53 |

Chuyển seed 44 từ đầu.

**Gate B3 · PASS**
