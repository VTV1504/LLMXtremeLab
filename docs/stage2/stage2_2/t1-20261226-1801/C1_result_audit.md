# II.2 · C1 · PASS

2026-12-26T18:33:01+07:00 → 2026-12-26T18:33:46+07:00 · 45.235 s. Ngoài đồng hồ huấn luyện T1.

## Mục tiêu, đầu vào, tiêu chí, lệnh dự kiến và rủi ro

Đối chiếu 27 bundle, 12.000 dòng log, manifest, hash, model, AdamW, mốc và CE/BPB/PPL. Chạy python -m t1_analysis.audit. Gate cần đủ từng seed, đúng 55.769 nhãn và stream đã khóa. Rủi ro nhầm điểm lịch sử hoặc lệch sampler. Không re-evaluate hoặc cập nhật trọng số.


## Thực hiện và bằng chứng

- `python -m t1_analysis.audit` · exit 0 · [log](logs/C1_1.log)

Cập nhật [tiến độ](progress.md), báo cáo này và [manifest kèm SHA-256](experiment_manifest.json).

Đã tạo t1_analysis/audit.py và [27 bản ghi validity](metrics/validity.json). PASS toàn bộ receipt, model, optimizer, counter, config, seed, lịch sử, công thức CE/BPB/PPL, replay sampler và hash 628 tệp. Mỗi điểm chấm đủ 55.769 nhãn. Đã kiểm 51 đối chiếu stream, 24 với GPT 2 và 27 với GPT 6. GPT 2 không có điểm bước 1.300. Không chấm lại logits, không mở test. Không loại seed.

| Seed | Mốc hợp lệ | Nhãn train | BPB cuối | Trạng thái |
|---|---:|---:|---:|---|
| 42 | 9 | 2.048.000 | 2,926591 | PASS |
| 43 | 9 | 2.048.000 | 2,908314 | PASS |
| 44 | 9 | 2.048.000 | 2,841072 | PASS |

Kiểm toán CPU offline, không tính vào training, không phát sinh update. T1 wall B1–B4 1.304,437 s, tổng train 1.200,141 s, overhead 104,296 s. Chuyển C2.

**Gate C1 · PASS**
