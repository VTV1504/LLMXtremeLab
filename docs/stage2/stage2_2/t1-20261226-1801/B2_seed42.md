# II.2 · B2 · PASS

2026-12-26T18:11:22+07:00 → 2026-12-26T18:18:32+07:00 · 430.453 s. T1 đã dùng 445.27 s, còn 1654.73 s.

## Mục tiêu, đầu vào, tiêu chí, lệnh dự kiến và rủi ro

Mục tiêu train seed 42 từ đầu. Đầu vào lock T1 và snapshot. Lệnh dự kiến python -m t1.run --worker B2. Yêu cầu đủ thời gian và tài nguyên, đúng hash và số mốc theo protocol, không mất hữu hạn. Rủi ro gồm chậm CPU, lỗi ghi đĩa, sai stream. Dừng an toàn nếu thiếu ngân sách.


## Thực hiện và bằng chứng

- `python -u -m t1.run --worker B2` · exit 0 · [log](logs/B2_1.log)

Cập nhật [tiến độ](progress.md), báo cáo này và [manifest kèm SHA-256](experiment_manifest.json).

PASS chín bundle, receipt, hash stream và 55.769 nhãn/mốc. Không cập nhật cấu hình. Đã tạo runs/stage2_2/t1-20261226-1801/seed42 gồm steps.jsonl, summary.json, point và bundle. Thời gian giây {'train': 403.9249999995809, 'cpu': 1559.5, 'evaluation': 16.108000000123866, 'probes': 0.42100000008940697, 'checkpoint': 2.1719999997876585}, tài nguyên byte {'ram': 9492140032, 'disk': 93085188096, 'peak': 383250432}. Số liệu validation, chưa suy luận về reasoning.

| Bước | Nhãn | BPB | PPL | Train s |
|---:|---:|---:|---:|---:|
| 0 | 0 | 7.917413 | 241.75678 | 0.00 |
| 100 | 51200 | 3.984827 | 15.83261 | 15.03 |
| 200 | 102400 | 3.748913 | 13.44421 | 29.99 |
| 300 | 153600 | 3.689785 | 12.90435 | 40.83 |
| 400 | 204800 | 3.631885 | 12.39671 | 52.06 |
| 1000 | 512000 | 3.426891 | 10.75467 | 109.31 |
| 1300 | 665600 | 3.322674 | 10.00517 | 138.44 |
| 2000 | 1024000 | 3.185650 | 9.09864 | 208.66 |
| 4000 | 2048000 | 2.926591 | 7.60312 | 403.92 |

Chuyển seed 43 từ đầu.

**Gate B2 · PASS**
