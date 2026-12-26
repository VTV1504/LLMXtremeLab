# 2-0a · Kiến trúc, dữ liệu và công cụ

Ngày 25/12/2026 · [Báo cáo và nhật ký kiểm tra](baseline_audit.md) · [Manifest tại gốc](../../baseline_manifest.json)

## Bản đồ repository đã khảo sát

| Vị trí | Trách nhiệm và điểm vào |
|---|---|
| [gpt_baseline](../../gpt_baseline/) | `__init__.py` đánh dấu package. [__main__.py](../../gpt_baseline/__main__.py) điều phối `python -m gpt_baseline` với prepare, train, evaluate, benchmark, generate. [data.py](../../gpt_baseline/data.py) xác minh byte, chia tập và tạo cửa sổ. [model.py](../../gpt_baseline/model.py) định nghĩa ModelConfig, CausalAttention, Block, GPT và generate. [experiment.py](../../gpt_baseline/experiment.py) quản lý RunConfig, RNG, train, evaluate và load. [benchmark.py](../../gpt_baseline/benchmark.py) đo forward, greedy và RAM. |
| Script gốc | [run_phase1_study.py](../../run_phase1_study.py) chạy ba seed, [summarize_phase1.py](../../summarize_phase1.py) tổng hợp. [run_scaling.py](../../run_scaling.py) chạy ma trận độ sâu, [analyze_scaling.py](../../analyze_scaling.py) kiểm tra và phân tích. [verify_reference.py](../../verify_reference.py) đối chiếu bản tham chiếu và replay. [render_phase1.py](../../render_phase1.py) dựng báo cáo. |
| [phase1_5](../../phase1_5/) | Package có `__init__.py`. `protocol.py` khóa cấu hình, chi phí và ma trận. `engine.py` chứa Trainer, checked và reference_check. `diagnostics.py` đo activation và gradient. `execute.py` điều phối các worker train và benchmark. `verify.py` kiểm snapshot, điểm đo và trạng thái. `analysis.py` tạo CSV, hiệu ghép cặp và Pareto. `manifest.py` cập nhật danh mục cũ. `plots.py` vẽ hình, `render.py` dựng báo cáo. Các script cấp package được gọi bằng python -m phase1_5.tên_module. |
| [configs](../../configs/) | phase1.json là GPT 6 block seed 42. phase1_study.json ấn định corpus, seed, số nhãn và metric. phase1_scaling.json ấn định thứ tự độ sâu, probe và mốc đo. [phase1_5/approved.json](../../configs/phase1_5/approved.json) quy định B, C, ngân sách, mốc FLOPs và đối chứng. Phê duyệt cũ chỉ áp dụng cho I.5. |
| [tests](../../tests/) | 28 test trong test_baseline, test_phase1_study, test_scaling, test_calibration và test_calibration_analysis. Kiểm tra dữ liệu, tính nhân quả, thống kê, checkpoint, phục hồi và ngân sách. |
| [runs](../../runs/) và [data](../../data/) | Corpus cục bộ. phase1-seed42 và replay-seed42, phase1-study, phase1-scaling, phase1_5/phase1-frozen và calibration, checkpoint_exports. phase1-preview là hiện vật phụ, không dùng để tính điểm. |
| Tài liệu và hạ tầng | [README](../../README.md), [AGENTS](../../AGENTS.md), REVISION, prompts và docs ghi quy trình, reports lưu kết quả. output/pdf, tmp/pdfs và __pycache__ là thư mục phụ. .github/modernize chứa công cụ môi trường. .gitattributes và .gitignore có mặt, thư mục hiện tại thiếu .git. |

**Môi trường.** Windows 11, Python 3.12.10, torch runtime 2.10.0+cpu, CUDA không khả dụng. Giao thức CPU FP32, bốn luồng. [requirements.txt](../../requirements.txt) dùng khoảng phiên bản, có nhánh riêng cho Intel macOS. Trên máy này metadata ghi psutil 7.2.2, NumPy 2.2.6, matplotlib 3.10.9, pandas 2.3.3, TensorFlow 2.20.0, tiktoken 0.13.0, JupyterLab 4.6.2, tqdm 4.67.1. Chỉ kiểm metadata các gói phụ. Pipeline GPT dùng PyTorch, đo tiến trình bằng psutil, không gọi tokenizer tiktoken hay TensorFlow. Chưa xác minh replay trên nền tảng khác.

## GPT đã kiểm chứng

```text
ids [B,T] → token + position → dropout → Block₁ → … → Blockₙ
           → LayerNorm → F.linear(token.weight) → logits [B,T,256]
mỗi Block    x → LN → causal MHA → dropout → +x = u
             u → LN → Linear → GELU → Linear → dropout → +u
```

T từ 1 đến 128, d = 128. Vị trí tuyệt đối học được 0…T−1 được tạo lại khi gọi forward. Token ID là byte gốc. Hidden [B,T,128], QKV gộp [B,T,384], tách Q, K, V mỗi tensor [B,4,T,32]. SDPA vuông causal cho phép mỗi query đọc chính nó và quá khứ trong hàng. Ghép bốn head rồi chiếu 128 chiều. LayerNorm trên trục cuối, có affine. MLP 128 → 512 → 128. Linear không bias. Dropout 0,1 ở embedding, xác suất attention và hai đầu ra nhánh residual, tắt trong eval. Embedding và linear khởi tạo chuẩn σ = 0,02. Hai projection cuối nhánh mỗi block dùng σ = 0,02/√(2n). Mỗi block trong Sequential có tham số độc lập.

| Thành phần | Phép đếm | Số tham số |
|---|---|---:|
| Token và head chung | 256 × 128 | 32.768 |
| Vị trí | 128 × 128 | 16.384 |
| Norm cuối | 2 × 128 | 256 |
| Mỗi attention | 4 × 128² | 65.536 |
| Mỗi MLP | 2 × 128 × 512 | 131.072 |
| Hai norm mỗi block | 4 × 128 | 512 |

Với n bộ trọng số block độc lập, **P(n) = 49.408 + 197.120n**. Đếm trực tiếp sau khi nạp strict ở cả ba seed cho từng độ sâu, trước khi đóng băng để suy luận.

| n | Tổng | Có thể train | Tensor tham số | Vai trò |
|---:|---:|---:|---:|---|
| 2 | 443.648 | 443.648 | 20 | Tham chiếu nhẹ |
| 4 | 837.888 | 837.888 | 36 | Đối chứng |
| 6 | 1.232.128 | 1.232.128 | 52 | Tham chiếu lịch sử |
| 8 | 1.626.368 | 1.626.368 | 68 | Đối chứng sâu |

## Dòng dữ liệu và trạng thái

1. Tiny Shakespeare có 1.115.394 byte, SHA-256 trong manifest. Giữ nguyên xuống dòng, không BOS, không token đặc biệt. Khoảng nửa mở train [0, 1.003.854), validation [1.003.854, 1.059.624), test khóa [1.059.624, 1.115.394). Hàm partitions chỉ trả train và validation.
2. Sau chia tập, lấy ngẫu nhiên có hoàn lại bốn cửa sổ 129 byte. X bỏ byte cuối, Y bỏ byte đầu. Mỗi bước có 512 nhãn. Seed 42, 43, 44, PyTorch deterministic và generator riêng cho sampler. Dropout dùng RNG chung với mô hình nên cùng seed dữ liệu không bảo đảm cùng mặt nạ khi đổi kiến trúc.
3. Xóa gradient → cross-entropy trung bình → backward → clip L2 toàn cục 1, dừng khi không hữu hạn → AdamW β = (0,9 và 0,95), decay 0,1 cho ma trận, 0 cho vector. LR chính 0,001 cố định, không scheduler hay warmup.
4. Validation eval, cộng NLL theo nhãn, 435 cửa sổ đủ và 89 nhãn cuối, tổng 55.769. Khôi phục mode, reset vị trí theo cửa sổ. CE theo nat/byte, BPB = CE/ln(2), PPL = exp(CE) theo byte. Lấy trung bình sau biến đổi từng seed. Probe train cố định lấy 8.192 nhãn đầu, dropout tắt.
5. Generate lấy tối đa 128 byte cuối, tính lại cả cửa sổ mỗi bước. Temperature 0 chọn argmax, dương lấy mẫu. Không KV cache. Khi trượt, vị trí mọi byte còn lại đổi nên cache của cửa sổ cũ không còn chính xác.
6. I dùng [load_checkpoint](../../gpt_baseline/experiment.py) kiểm format, protocol, hash corpus khai báo, weights_only trên CPU và strict. Tự kiểm checksum tệp trước khi nạp. I.5 dùng [checked và Trainer.restore](../../phase1_5/engine.py), đối chiếu biên nhận, offset, lịch sử, sampler, model, AdamW và RNG. Không tráo hai loader. Đánh giá bản I.5 chỉ cần nạp model sau kiểm tra, tránh gọi optimizer.
