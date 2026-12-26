# II.1 · Nền tảng Pure Recursive Transformer

25/12/2026 · [Yêu cầu II.1](../../prompts/phase_2/2-1.md) · [Manifest](stage2_1_manifest.json) · [Đề xuất II.2](stage2_2_training_proposal.md)

**Đã hoàn thành M1 và kiểm đúng. Đề nghị GO kỹ thuật để PI xét II.2.** Mô hình 443.648 tham số dùng hai block ba lượt, có sáu lần thực thi. R = 1 tái hiện GPT 2 block trên fixture kiểm tra. Chưa có bằng chứng M1 tốt hơn baseline về chất lượng hoặc reasoning. Không cập nhật trọng số và không chuyển sang II.2.

## 1. Hiện trạng, quyết định và cơ sở kỹ thuật

Trước II.1 chỉ có GPT block độc lập cùng các [kế hoạch II.0](implementation_plan.md) và [II.0B](hybrid_architecture_design.md). Đã đọc AGENTS, các tài liệu II.0/II.0B, manifest, cấu hình, test và code. Đã ghi [đặc tả](stage2_design.md) và [kế hoạch nghiệm thu](acceptance_test_plan.md) trước mã. Không lấy tín hiệu probe feedback làm bằng chứng M1.

Chọn kế thừa GPT để dùng lại nguyên khởi tạo theo P, embedding, từng Block, norm, trọng số head, generate và tên khóa strict. Thay cách duyệt Sequential bằng chỉ số vật lý lặp. Không sao chép block trong M1, không lưu hidden qua forward. API mặc định trả logits. Trace tùy chọn nhận các bản sao đã detach, giữ graph chính. Chỉ dùng hook tạm trong fixture với finally. Tách R khỏi ModelConfig.layers. Prelude/Coda có thể cấu hình, chưa chạy biến thể. Không sửa Trainer cũ.

## 2. Tệp mới

| Tệp | Vai trò |
|---|---|
| [recursive_gpt/__init__.py](../../recursive_gpt/__init__.py), [model.py](../../recursive_gpt/model.py) | API Recurrence và RecursiveGPT |
| [diagnostics.py](../../recursive_gpt/diagnostics.py) | Trace tổng hợp hoặc theo token và phân tích gradient từng lượt |
| [test_recursive_gpt.py](../../tests/test_recursive_gpt.py), [stage2_1_resources.py](../../tests/stage2_1_resources.py) | Unit test và fixture tài nguyên độc lập |
| [stage2_design.md](stage2_design.md), [acceptance_test_plan.md](acceptance_test_plan.md) | Đặc tả và ngưỡng khóa trước chạy |
| [experiment_protocol.md](experiment_protocol.md), [experiment_matrix.md](experiment_matrix.md) | Giả thuyết, tiêu chí và so sánh matched |
| [stage2_1_implementation_report.md](stage2_1_implementation_report.md), [stage2_1_correctness_report.md](stage2_1_correctness_report.md) | Báo cáo chung và chi tiết nghiệm thu |
| [stage2_1_gradient_diagnostics.md](stage2_1_gradient_diagnostics.md), [stage2_1_initialization_diagnostics.md](stage2_1_initialization_diagnostics.md) | Phân tích gradient và trạng thái |
| [stage2_1_resource_estimate.md](stage2_1_resource_estimate.md), [stage2_2_training_proposal.md](stage2_2_training_proposal.md) | Dự toán và phương án trình duyệt |
| [stage2_1_test_results.json](stage2_1_test_results.json), [stage2_1_manifest.json](stage2_1_manifest.json) | Dữ liệu đo, phạm vi và checksum |

Không chỉnh tệp cũ. Các báo cáo chuyên đề dùng chung nhật ký lệnh, môi trường, quyết định và giới hạn trong tài liệu này.

## 3. Xác minh trước và sau

| Kiểm tra | Trước | Sau |
|---|---:|---:|
| Tệp theo baseline_manifest.json | 42/42 | 42/42 |
| Corpus SHA-256 và checkpoint theo index | 1 và 136/136 | 1 và 136/136 |
| Mã thực thi và hiện vật manifest I.5 | 5/5 và 19/19 | 5/5 và 19/19 |
| ZIP I.5 và các tệp bên trong | 1 và 110/110 | 1 và 110/110 |
| So bản làm việc với danh mục cũ sau khi loại manifest động như verifier cũ | 108/109 | 108/109 |

**Khác biệt đã có từ đầu.** [Prompt II.1 hiện hành](../../prompts/phase_2/2-1.md) dài 13.222 byte, hash 9f28fd20…9ddd. Prompt thiết kế trong snapshot dài 2.282 byte, hash 83a2e5fd…b0d0. Đây là tệp chỉ dẫn mới của nhiệm vụ, ngoài danh sách 42 tệp của baseline_manifest. Trình frozen_check cũ sẽ báo khác prompt nếu đối chiếu trực tiếp cả cây làm việc. Không đánh dấu trình đó pass. ZIP và nội dung lưu trong ZIP khớp. Lần liệt kê đầu thiếu đường dẫn output/pdf/phase1_5.pdf trong tập kiểm tra tạm. Đã lấy chính danh sách manifest để kiểm lại và xác nhận PDF khớp.

Hash tổng hợp trước và sau của 611 tệp cũ là `a6b99a87449531c30ed0def17c025b23912bcbeed4275a1bc6b9ffe5819e9295`. Tập gồm mã gốc, test cũ, cấu hình, data, runs, reports, tài liệu I.5 và II.0, manifest, tệp được snapshot hoặc manifest nêu và prompt II.1. Dùng SHA-256 của JSON ánh xạ đường dẫn POSIX sang hash tệp, sắp khóa, không khoảng trắng. Không có thay đổi hiện vật baseline.

## 4. Lệnh, môi trường và kết quả thật

Windows 11, Python 3.12.10, torch 2.10.0+cpu, psutil 7.2.2. CPU FP32, 4 luồng. Dùng Get-ChildItem, Get-Content, Select-String và git status --short. Các phép chạy Python qua PowerShell đặt PYTHONDONTWRITEBYTECODE=1, PYTHONUTF8=1. Dùng subprocess với timeout 240 giây cho từng nhóm test chính, giới hạn tổng 900 giây. Các lệnh dưới đây tái hiện nhóm đã chạy từ thư mục gốc.

```powershell
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
python -m unittest -v tests.test_recursive_gpt
python -m tests.stage2_1_resources
python -m unittest -v tests.test_baseline.ModelTests tests.test_baseline.DataTests tests.test_calibration_analysis
```

Trong phiên dùng python - qua stdin và python -c gọi unittest.TestLoader cho RecursiveTests với failfast, gom RESULTS và xuất JSON. Dùng stdin kiểm hash, đọc ZIP, tái tạo sampler và tổng hợp báo cáo. Chỉ băm toàn corpus để xác minh nguồn, chỉ lấy byte train cho replay sampler. Không tạo split test trong bộ nhớ hoặc mở test để chấm.

- **8/8 test mới, 13/13 test cũ được chọn đạt**. Không chạy 15 test cũ còn lại. 0 optimizer update. Cùng phép toán và RNG khớp tuyệt đối. Max sai số gradient khi cộng bản sao là 1,49 × 10⁻⁸. 60/60 bản ghi hash sampler đối chứng khớp. Cache, temporal và resume trainer mới là N/A.
- Ba tiến trình chính mất khoảng 7,24 + 6,63 + 2,68 = 16,55 giây kể cả khởi động. Kiểm hash, replay và đọc lại kết quả tách riêng, tổng thời gian kiểm tra dưới 2 phút kể cả các lần rà lại, trong trần 15 phút. Không tính thời gian soạn mã và tài liệu.
- Fixture forward + backward 75,00 ms trung bình cho 512 nhãn, peak tiến trình 330,65 MiB trước I/O. Dự toán T1 20,90 phút theo mean, 22,89 phút theo kịch bản P95. Không có số đo train hoặc BPB M1 trên corpus.

## 5. Giới hạn và trình duyệt

Không có .git nên không có commit. Không init, commit hay push. Đề xuất bổ sung *.pt, *.pth, *.ckpt, *.safetensors, *.zip, tmp/ và .github/modernize/.runtime/ sau ngoại lệ hiện tại của .gitignore nếu quản lý phiên bản. Đề xuất snapshot local II.1 mới trong thư mục riêng có timestamp, chứa mã, tests, tài liệu và manifest, kiểm tra từng thành viên ZIP và giữ một bản độc lập. Không ghi đè snapshot I.5. Chưa tạo snapshot mới.

Các giả định gồm fixture tổng hợp seed 42, kernel CPU hiện hành và dự phòng T1. Khác biệt prompt cũ cần được ghi nhận khi tái kiểm toàn bộ cây lịch sử. Chưa có blocker kỹ thuật M1 trong phạm vi kiểm đúng. Đề nghị PI xem xét giao thức, mức giảm thực tiễn 0,02 BPB, trần 35 phút và thiết kế adapter/resume trước khi chuyển tiếp. **Chưa chạy T1, F1, T2, S, validation toàn tập hoặc test cuối.**
