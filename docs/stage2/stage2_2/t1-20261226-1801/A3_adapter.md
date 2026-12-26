# II.2 · A3 · PASS

2026-12-26T18:04:57+07:00 → 2026-12-26T18:06:38+07:00 · 101.797 s. Ngoài đồng hồ huấn luyện T1.

## Mục tiêu, đầu vào, tiêu chí, lệnh dự kiến và rủi ro

Tạo adapter và CLI theo khóa A2. Dự kiến python -m t1.adapter smoke và unittest trên fixture. Kiểm CE giảm ở batch lặp, forward/backward/AdamW, evaluate, hash, observer bảo toàn RNG và mode. Rủi ro phụ thuộc trạng thái, chi phí probe, gradient qua vòng. Không dùng corpus.


## Thực hiện và bằng chứng

- `python -m t1.adapter smoke` · exit 0 · [log](logs/A3_1.log)
- `python -m unittest -v tests.test_t1_adapter` · exit 0 · [log](logs/A3_2.log)

Cập nhật [tiến độ](progress.md), báo cáo này và [manifest kèm SHA-256](experiment_manifest.json).

Đã tạo t1/adapter.py và tests/test_t1_adapter.py. M1 dùng lại RecursiveGPT, Stream theo unfold và randint, ba hash riêng. Lịch probe tách khỏi update, fork RNG và khôi phục mode. CLI smoke chỉ nhận tensor tổng hợp. PASS 3/3 test. 20 bước trên batch lặp làm BPB fixture giảm từ 8,1245 xuống 1,3822, thời gian cập nhật 1,813 s, peak 352.813.056 byte. Không suy ra chất lượng corpus. Chưa thực hiện checkpoint, CLI chạy thật và gate ngân sách. Tiếp theo A4.

**Gate A3 · PASS**
