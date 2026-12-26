# II.2 · B4 · PASS

2026-12-26T18:25:33+07:00 → 2026-12-26T18:32:51+07:00 · 438.344 s. T1 đã dùng 1304.25 s, còn 795.75 s.

## Mục tiêu, đầu vào, tiêu chí, lệnh dự kiến và rủi ro

Mục tiêu train seed 44 từ đầu. Đầu vào lock T1 và snapshot. Lệnh dự kiến python -m t1.run --worker B4. Yêu cầu đủ thời gian và tài nguyên, đúng hash và số mốc theo protocol, không mất hữu hạn. Rủi ro gồm chậm CPU, lỗi ghi đĩa, sai stream. Dừng an toàn nếu thiếu ngân sách.


## Thực hiện và bằng chứng

- `python -u -m t1.run --worker B4` · exit 0 · [log](logs/B4_1.log)

Cập nhật [tiến độ](progress.md), báo cáo này và [manifest kèm SHA-256](experiment_manifest.json).

PASS chín bundle, receipt, hash stream và 55.769 nhãn/mốc. Không cập nhật cấu hình. Đã tạo runs/stage2_2/t1-20261226-1801/seed44 gồm steps.jsonl, summary.json, point và bundle. Thời gian giây {'train': 403.6870000005001, 'cpu': 1587.0625, 'evaluation': 15.623999999836087, 'probes': 0.39099999994505197, 'checkpoint': 1.8890000000828877}, tài nguyên byte {'ram': 9376882688, 'disk': 92915949568, 'peak': 383000576}. Số liệu validation, chưa suy luận về reasoning.

| Bước | Nhãn | BPB | PPL | Train s |
|---:|---:|---:|---:|---:|
| 0 | 0 | 8.060066 | 266.88344 | 0.00 |
| 100 | 51200 | 3.918629 | 15.12254 | 10.11 |
| 200 | 102400 | 3.700908 | 13.00422 | 21.17 |
| 300 | 153600 | 3.643609 | 12.49786 | 33.58 |
| 400 | 204800 | 3.631107 | 12.39002 | 44.11 |
| 1000 | 512000 | 3.426430 | 10.75123 | 104.95 |
| 1300 | 665600 | 3.321156 | 9.99465 | 134.58 |
| 2000 | 1024000 | 3.170465 | 9.00337 | 203.69 |
| 4000 | 2048000 | 2.841072 | 7.16553 | 403.69 |

Đủ 12.000 bước, 6.144.000 nhãn và 27 checkpoint, không resume. Chuyển C1.

**Gate B4 · COMPLETE**
