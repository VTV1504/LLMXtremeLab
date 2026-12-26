# Hiệu chỉnh GPT Baseline · Báo cáo cuối Giai đoạn I.5

**24/12/2026** · [PDF 9 trang](../../output/pdf/phase1_5.pdf) · [Manifest](../../docs/phase1_5/experiment_manifest.json) · [Kết quả từng lượt](runs.csv) · [Đặc tả F](../../docs/phase1_5/stage2_design_proposal.md)

## 1. Kết luận theo câu hỏi nghiên cứu

**Giữ GPT 6 block làm Historical Baseline và GPT 2 block làm Lightweight Baseline.** Trên Tiny Shakespeare với LR cố định 0,001, 2 block là lựa chọn hiệu quả nhất trong các điểm so sánh cùng chi phí. Khi giữ cùng số byte-token, thứ hạng thay đổi theo mốc. GPT 8 block dẫn đầu ở bước 1.000 và 2.000. Ở bước 4.000, 2 block vượt cả ba mô hình sâu hơn trên từng seed. Kết quả này cho thấy cần cả đối chứng cùng số token lẫn cùng chi phí khi đánh giá mô hình mới.

| Câu hỏi | Trả lời trong phạm vi dữ liệu đã đo |
|---|---|
| 2 block có liên tục dẫn đầu? | Không. Ở 4.000 bước, điểm trung bình thấp hơn 6 block 0,0828 bits/byte và thấp hơn 8 block 0,0392 bits/byte. |
| Mô hình sâu thu hẹp khoảng cách? | Có giai đoạn vượt lên rồi mất lợi thế. Hiệu 8 trừ 2 lần lượt là +0,0222, −0,0897, −0,0411 và +0,0392 ở các bước 400, 1.000, 2.000 và 4.000. |
| Độ nhạy LR? | Cả hai độ sâu có điểm tốt nhất tại 0,001 trong pilot. Đổi lên 0,003 làm đảo chiều so sánh. Pilot chỉ có seed 42. |
| Chưa học đủ hoặc bất ổn? | Từ 2.000 tới 4.000 tất cả độ sâu còn giảm validation 0,260–0,350 bits/byte sau làm tròn. Có đỉnh gradient sớm và clipping kéo dài. Không có lượt phân kỳ đến NaN/Inf. |
| 4.000 bước đã đủ? | Đủ chỉ ra thứ hạng không cố định và hiệu quả theo ngân sách đã thử. Chưa xác lập điểm hội tụ, chi phí tối ưu dài hạn hay năng lực suy luận. |

## 2. Hiện trạng, phạm vi và quyết định trước khi chạy

Giai đoạn I chỉ lưu trọng số ở bước 400. [Audit A](../../docs/phase1_5/baseline_audit.md) cho thấy không có trạng thái AdamW và RNG để nối chính xác. Đã chụp [snapshot và checksum](../../docs/phase1_5/local_freeze.md) trước khi triển khai. Đã chạy mới từ bước 0, giữ nguyên mô hình, hai mốc tham chiếu, tập dữ liệu và cách chấm. Tài liệu audit ngày 23/12 mô tả trạng thái trước phê duyệt. [Phê duyệt](../../prompts/phase_1/1-final_b.md) và manifest hiện hành thay thế trạng thái chờ của các kế hoạch cũ.

B gồm 12 lượt tuần tự, bốn độ sâu × ba seed. Ưu tiên 2 và 6 block seed 42. C có sáu ô, bốn lượt bổ sung. Hai ô 0,001 lấy từ B tại bước 1.000. Tổng **16 lượt, 52.000 cập nhật, 26.624.000 byte-token**, thấp hơn trần 18 lượt và 27.648.000 byte-token. Không thay LR của B, không tăng seed và không dùng test cuối.

## 3. Phương pháp và cơ sở kỹ thuật

- Máy Intel Core i5-1135G7, Windows 11, Python 3.12.10, torch 2.10.0+cpu, 4 luồng, FP32 deterministic. [Cấu hình gốc](../../configs/phase1.json) và [ma trận đã duyệt](../../configs/phase1_5/approved.json). Mỗi tiến trình huấn luyện hoặc suy luận chỉ chạy khi tiến trình trước hoàn tất.
- Tiny Shakespeare nguyên byte, ID 0–255. Train 1.003.854 byte, validation 55.770, test khóa 55.770. Mỗi bước lấy ngẫu nhiên có hoàn lại 4 cửa sổ, mỗi cửa sổ 128 cặp dự đoán byte kế tiếp. Tổng token bao gồm lấy mẫu lặp. Chấm mỗi nhãn validation đúng một lần, kể cả phần dư 89 nhãn. Tắt dropout và đặt lại vị trí từ đầu mỗi cửa sổ.
- Decoder-only Pre-LN, chiều 128, 4 head, GELU, MLP 512, dropout 0,1, vị trí học được, token embedding dùng chung head. Các block độc lập. P(n) = 49.408 + 197.120n. Giữ quy tắc σ projection residual bằng 0,02 / √(2n). AdamW β = (0,9, 0,95), weight decay 0,1 trên ma trận. Clip norm toàn cục 1,0.
- B lưu đầy đủ các bước 0, 100, 200, 300, 400, 1.000, 2.000 và 4.000. C lưu sáu mốc đến 1.000. Tại mỗi mốc chính, lưu trọng số, AdamW, RNG CPU, generator, chỉ số cửa sổ, lịch sử, thời gian tích lũy, metadata và tệp SHA-256. Dùng seed giống nhau để ghép cặp dữ liệu. Không giả định hai độ sâu có cùng khởi tạo hoặc dropout.
- Cross-entropy là NLL chia số nhãn. Bits/byte = CE / ln(2). Perplexity = exp(CE). Chuyển đổi trước khi lấy trung bình số học. Báo trung bình ± SD mẫu trên ba seed đối với B. Các checkpoint một lượt phụ thuộc nhau. Không tính 120 checkpoint thành 120 quan sát độc lập.
- Tại ba mức chi phí, lấy bước nguyên gần nhất từ FLOPs mỗi bước. Mức bổ sung 1.300 của GPT 6 block đã được chọn trước khi chạy vì cả bốn độ sâu đều đạt được trong ngân sách. Hạch toán theo công thức đã duyệt, không nội suy loss.

## 4. B · Cùng số token

| Block | Tham số | Seed 42 | Seed 43 | Seed 44 | Bits/byte trung bình ± SD | Perplexity | CE validation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 443.648 | 2,7562 | 2,7741 | 2,7496 | **2,7600 ± 0,0127** | 6,774 | 1,9131 |
| 4 | 837.888 | 2,8326 | 2,8828 | 2,7881 | 2,8345 ± 0,0474 | 7,136 | 1,9647 |
| 6 | 1.232.128 | 2,8418 | 2,8548 | 2,8316 | 2,8427 ± 0,0116 | 7,174 | 1,9704 |
| 8 | 1.626.368 | 2,8134 | 2,8059 | 2,7781 | 2,7991 ± 0,0186 | 6,961 | 1,9402 |

Mỗi giá trị tại bước 4.000 dùng 2.048.000 token. Hiệu 2 trừ 6 theo từng seed là −0,0856, −0,0807 và −0,0820. Trung bình −0,0828 ± 0,0025. Tại 1.000 bước, chiều hiệu ngược lại trên cả ba seed. Ở bước 2.000, hiệu trung bình +0,0071 nhưng seed 42 có dấu âm. Các chênh lệch là mô tả, chưa khẳng định ý nghĩa thống kê.

| Block | Bước 400 | Bước 1.000 | Bước 2.000 | Bước 4.000 |
|---|---:|---:|---:|---:|
| 2 | **3,5789** | 3,4288 | 3,1095 | **2,7600** |
| 4 | 3,5921 | 3,3915 | 3,1387 | 2,8345 |
| 6 | 3,5975 | 3,3771 | 3,1024 | 2,8427 |
| 8 | 3,6011 | **3,3391** | **3,0684** | 2,7991 |

![Đường học theo bước, token, thời gian và FLOPs](learning.png)

Mỗi đường mảnh là một seed, đường đậm là trung bình, thanh dọc là ±1 SD mẫu. Trục thời gian dùng đồng hồ thực của mỗi lượt và trung bình tọa độ thời gian cho đường đậm. Đồ thị bắt đầu từ bước 100 để tránh che khuất diễn biến sau khởi tạo. [Bảng đầy đủ](curves.csv) có cả bước 0 và [trung bình](means.csv) có cả bước phụ.

## 5. B và E · Cùng chi phí ước tính

FLOPs huấn luyện ước tính bằng 6N × [n(12d² + 2Td) + dV] với N token, n block, d = T = 128, V = 256. Mỗi multiply-add là hai phép tính, forward và backward xấp xỉ ba lần forward. Tính ma trận attention đầy đủ. Không gồm phi tuyến, optimizer, ghi tệp hoặc chấm điểm. Kết quả là lượng tính toán theo mô hình chi phí lý thuyết, không phải bộ đếm phần cứng.

| Mốc của 6 block | Block | Bước chấm | Token | TFLOP ước tính | Lệch so với mốc | Validation bits/byte ± SD |
|---:|---:|---:|---:|---:|---:|---:|
| 400 | 2 | 1.147 | 587.264 | 1,73191 | +0,0291% | **3,3453 ± 0,0188** |
| 400 | 4 | 593 | 303.616 | 1,73111 | −0,0174% | 3,5508 ± 0,0164 |
| 400 | 6 | 400 | 204.800 | 1,73141 | 0 | 3,5975 ± 0,0127 |
| 400 | 8 | 302 | 154.624 | 1,73282 | +0,0814% | 3,6420 ± 0,0064 |
| 1.000 | 2 | 2.867 | 1.467.904 | 4,32903 | +0,0116% | **2,8975 ± 0,0498** |
| 1.000 | 4 | 1.483 | 759.296 | 4,32923 | +0,0163% | 3,2395 ± 0,0060 |
| 1.000 | 6 | 1.000 | 512.000 | 4,32852 | 0 | 3,3771 ± 0,0257 |
| 1.000 | 8 | 754 | 386.048 | 4,32631 | −0,0512% | 3,4498 ± 0,0161 |
| 1.300 | 2 | 3.727 | 1.908.224 | 5,62758 | +0,0089% | **2,7809 ± 0,0174** |
| 1.300 | 4 | 1.928 | 987.136 | 5,62829 | +0,0215% | 3,1568 ± 0,0045 |
| 1.300 | 6 | 1.300 | 665.600 | 5,62708 | 0 | 3,2644 ± 0,0217 |
| 1.300 | 8 | 981 | 502.272 | 5,62879 | +0,0304% | 3,3308 ± 0,0096 |

Ở mốc giữa, so cùng 512.000 token thì 6 block tốt hơn 2 block. Khi so khoảng 4,33 TFLOP, 2 block đã xử lý gần 2,87 lần số token của 6 block và tốt hơn 0,4795 bits/byte. Ba mức đều có lợi cho 2 block trên từng seed. Đây là lợi thế thực nghiệm theo chi phí, không cho phép suy ra rằng cùng số token thì mô hình nông luôn tốt hơn. [66 đối chiếu ghép cặp](paired.csv) gồm cả hai mốc tham chiếu và chênh lệch riêng từng seed.

**Biên Pareto.** Xét các điểm có bước dương. Một điểm bị chi phối nếu điểm khác không tệ hơn cả chi phí lẫn bits/byte và tốt hơn ở ít nhất một tiêu chí. Biên theo FLOPs và theo thời gian train của B chỉ gồm 2 block trên cả trung bình và từng seed. Đối với số tham số, xét từng mốc token chính riêng. Ở bước 1.000, cả bốn độ sâu đều trên biên trung bình. Bước 2.000 còn 2, 6, 8 block. Bước 4.000 chỉ còn 2 block. Biên rời rạc phụ thuộc mật độ các điểm đã đo. [Chi tiết B và C tách riêng](pareto.csv).

![Biên hiệu năng và điểm chấm trực tiếp](frontiers.png)

## 6. C · Pilot LR, seed 42

| LR | 2 block | 6 block | Δ 6 trừ 2 | Thay đổi Δ so với 0,001 | Tỷ lệ vượt clip 2 / 6 |
|---:|---:|---:|---:|---:|---:|
| 0,0003 | 3,5358 | 3,5042 | −0,0315 | +0,0444 | 92,2% / 84,3% |
| 0,001 | **3,4345** | **3,3585** | −0,0760 | 0 | 36,6% / 16,7% |
| 0,003 | 3,6319 | 3,6440 | +0,0121 | +0,0881 | 1,2% / 3,5% |

Cả hai mô hình đều có điểm tốt nhất ở 0,001 trong ba LR thử tại bước 1.000. LR 0,003 cho kết quả kém hơn lần lượt 0,1974 và 0,2855 bits/byte, dù clipping ít hơn. LR 0,0003 kém hơn 0,1013 và 0,1457. Đảo hạng ở LR cao là tín hiệu cần kiểm tra lại, không đủ bằng chứng về tương tác tổng quát. Không điều chỉnh B. Không mở rộng seed.

Hai ô cũ dùng [checkpoint B tại bước 1.000](../../runs/phase1_5/calibration/reuse.json). LR cố định không phụ thuộc tổng bước. Cùng lịch đánh giá đến bước 1.000, cùng protocol và dữ liệu. Kiểm tra lại trọng số khởi tạo và RNG theo độ sâu giữa các LR, hash batch và bộ đếm AdamW. Không giả lập kết quả cho lượt độc lập ở LR 0,001. Bảng [pilot](pilot.csv) ghi đủ hiệu. Trong curves.csv, dòng C có reused=True trỏ đến lượt B, không được cộng thêm vào tổng chi phí. Với các chẩn đoán LR 0,001 phải cắt lịch sử B ở bước 1.000.

## 7. D · Gradient, residual và xu hướng

| Block | Median gradient | P95 gradient | Tỷ lệ vượt 1 | Tỷ lệ 100 bước cuối | Gradient block đầu / cuối, bước 2.001–4.000 |
|---:|---:|---:|---:|---:|---:|
| 2 | 1,3304 | 1,6565 | 83,75% | 100% | 0,915 / 0,258 |
| 4 | 1,1768 | 1,4276 | 78,73% | 100% | 0,694 / 0,191 |
| 6 | 0,9958 | 1,2085 | 47,58% | 55,33% | 0,519 / 0,184 |
| 8 | 0,8986 | 1,0777 | 14,48% | 10,67% | 0,393 / 0,154 |

Median và P95 là trung bình thống kê từng seed. Đo L2 toàn mô hình và từng block trước clipping. Đỉnh lớn nhất là 192,42 tại bước 11 của 4 block seed 42. Tất cả đỉnh theo lượt B nằm trong 18 bước đầu. Có dao động nhỏ, chẳng hạn 8 block seed 44 tăng từ 3,3205 tại 981 lên 3,3415 tại 1.000. Không có gradient mất hữu hạn hoặc lượt nghiên cứu bị gián đoạn. Tần suất clipping rất khác nhau, nên cùng LR danh nghĩa không đảm bảo mức cập nhật giống nhau. Không thay ngưỡng sau quan sát.

Với đầu vào X và đầu ra Y của block trên probe 4 × 128 byte đầu train, tỷ lệ residual là ‖Y−X‖F / ‖X‖F. Relative change là trung bình theo token của ‖y−x‖₂ / ‖x‖₂. Cosine đo theo token rồi lấy trung bình. Đo ở các checkpoint chính, tắt dropout, không lưu graph. Với GPT 6 block tại bước 4.000, residual đầu / cuối là 24,66 / 0,52, relative change 24,59 / 0,48 và cosine 0,15 / 0,93. Chuẩn đầu vào nhỏ có thể làm tỷ số lớn ở block đầu. Không đủ căn cứ loại bỏ block có cosine cao.

![Gradient và activation theo vị trí block](diagnostics.png)

**Hội tụ.** GPT 2 block giảm từ 3,1095 xuống 2,7600 bits/byte giữa bước 2.000 và 4.000. Chênh lệch CE validation trừ probe train tăng từ 0,0416 lên 0,1242 nat/byte. GPT 6 block giảm từ 3,1024 xuống 2,8427 bits/byte, chênh lệch CE tăng từ 0,0234 lên 0,1046. Mẫu train chỉ là một đoạn cố định. Chưa có bằng chứng validation xấu dần kéo dài. Đây chưa phải kết luận hội tụ hay overfitting.

![Các đường cross-entropy và perplexity](loss.png)

## 8. Chi phí và bộ nhớ

| Block | Train giây/lượt | Train token/s | Forward median / P95 ms | Sinh byte/s | RAM train / suy luận MiB |
|---:|---:|---:|---:|---:|---:|
| 2 | 151,32 | 13.557 | 1,46 / 2,03 | 646,0 | 309,8 / 271,4 |
| 4 | 277,50 | 7.382 | 2,76 / 3,65 | 361,0 | 338,2 / 277,9 |
| 6 | 414,97 | 4.941 | 4,18 / 4,96 | 202,8 | 364,9 / 282,9 |
| 8 | 562,60 | 3.644 | 5,46 / 6,46 | 165,7 | 391,8 / 290,2 |

Bảng là trung bình ba lượt B. Mỗi checkpoint cuối dùng tiến trình suy luận mới, batch 1, prompt 128 byte, greedy 32 byte không KV cache. Forward 10 warmup + 100 lượt, sinh 2 warmup + 20 lượt. RAM là peak working set Windows cả tiến trình, gồm thư viện, đánh giá và nạp checkpoint đầy đủ. Không diễn giải chênh lệch RAM như dung lượng trọng số. Thông lượng tính bằng số token chia thời gian. Một phiên mỗi lượt có thể chịu ảnh hưởng nhiệt độ và tải nền.

- **Đo trực tiếp** trên cả B và C, thời gian thực 4.900,80 giây (81,68 phút) gồm 75,76 phút B và 5,92 phút C. Vòng train 4.501,39 giây, CPU cộng dồn 17.618,69 giây, đánh giá trong train 201,33 giây và ghi kèm tính hash checkpoint khoảng 7,90 giây. Phần còn lại gồm khởi động, kiểm chứng, I/O khác và benchmark. Chấm lại và tổng hợp số liệu mất thêm 179,72 giây. Tổng hai phần 84,68 phút, chưa tính viết mã và dàn trang.
- **Tính từ dữ liệu đo** gồm CE, bits/byte, perplexity, tỷ lệ clipping, thời gian trung bình, tốc độ, SD, hiệu ghép cặp và biên Pareto.
- **Ước tính** 185,62 TFLOP cho toàn bộ cập nhật, không tính lượt đánh giá. Chưa đo điện năng. Trần 180 phút là thời gian thực, không cộng giây CPU của các luồng vào trần này.

## 9. Kiểm thử, sự cố và khả năng tái lập

28/28 kiểm thử đạt, gồm [20 kiểm thử gốc](../../docs/phase1_5/test_inventory.md), [5 kiểm thử phục hồi và protocol](../../tests/test_calibration.py) cùng [3 kiểm thử phân tích](../../tests/test_calibration_analysis.py). Khôi phục giữa chừng trên tensor kiểm thử khớp chính xác model, AdamW, RNG, sampler, loss và gradient với chạy liên tục. Bật/tắt diagnostics không làm đổi trọng số kiểm thử. Cả 12 lượt B khớp checkpoint Giai đoạn I bước 400, kể cả hash chuỗi nhãn. Không nới dung sai.

**16 lượt hoàn thành, 0 lượt nghiên cứu thất bại, 0 lượt gián đoạn.** 120 checkpoint chính đã nạp lại, đối chiếu trạng thái, chấm lại validation, probe và activation. 30 điểm phụ chỉ lưu số đo, đã kiểm tra ngân sách, sampler và nhất quán số học, không có trọng số để chấm lại. Tổng cộng 150 điểm độc nhất, 162 dòng đường học khi thêm 12 dòng C dùng lại. Không sử dụng test cuối. [Bảng tổng kiểm](summary.json).

Dữ liệu và checkpoint lưu ngoài Git trong [thư mục chạy](../../runs/phase1_5/calibration/). Không khởi tạo hay push Git. Các tệp lớn giữ cục bộ. Lưu ý khi kiểm chứng lại phải có corpus nguyên byte, snapshot, các tham chiếu ban đầu và môi trường tương thích. Nạp model I.5 bằng Trainer.restore trên một trainer mới, dùng receipt cùng tên. Đây là API khôi phục trạng thái, trình chạy nghiên cứu không tự ghi tiếp lên thư mục đã có.

## 10. Mã nguồn, tệp và lệnh

Nguồn mới trong [phase1_5](../../phase1_5/) gồm protocol, engine, diagnostics, execute, verify, analysis, plots, render và manifest. Dùng lại mã mô hình và đánh giá Giai đoạn I. Cấu hình riêng trong [configs/phase1_5](../../configs/phase1_5/). [Manifest](../../docs/phase1_5/experiment_manifest.json) là tài liệu đã cập nhật. Báo cáo, diễn giải, hình và CSV ở đây, PDF trong output/pdf. Snapshot đã lưu bản manifest trước khi cập nhật.

| Bảng | Nội dung |
|---|---|
| [runs.csv](runs.csv) | Mỗi lượt một dòng, chi phí, benchmark và gradient |
| [curves.csv](curves.csv), [means.csv](means.csv) | Mỗi seed, từng mốc và trung bình B |
| [paired.csv](paired.csv), [pareto.csv](pareto.csv) | Hiệu ghép cặp, điểm bị chi phối và điểm trên biên |
| [pilot.csv](pilot.csv) | Chênh lệch theo LR và tương tác |
| [gradients.csv](gradients.csv), [intervals.csv](intervals.csv), [layers.csv](layers.csv) | 52.000 bước, 520 đoạn 100 bước và 576 bản ghi theo block |

Lịch sử lệnh chính, không dùng lại đường dẫn đầu ra để chạy thí nghiệm mới. Đã khảo sát với Get-ChildItem, Get-Content, Get-PSDrive, Get-CimInstance và thực hiện snapshot bằng Python zipfile, hashlib. Để dựng PDF, Python runtime của Codex có ReportLab 4.4.10, pypdf 6.21.4 và font Arial của Windows. Biểu đồ dùng matplotlib 3.10.9 trên môi trường nghiên cứu.

```powershell
python -m unittest discover -s tests -v
python verify_reference.py
python -u -m phase1_5.execute runs/phase1_5/calibration
python -m phase1_5.manifest runs/phase1_5/calibration
python -u -m phase1_5.analysis runs/phase1_5/calibration reports/phase1_5
python -m phase1_5.plots
& "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe" -m phase1_5.render
pdftoppm -scale-to 1000 -png output/pdf/phase1_5.pdf tmp/pdfs/report
python -m phase1_5.manifest runs/phase1_5/calibration --report reports/phase1_5
```

Muốn kiểm tra lại mà không train, dùng lệnh analysis với cùng thư mục nguồn và thư mục kết quả mới. Không gọi execute. Các số chẩn đoán và chi phí dựa trên bản mã đã băm trong study.json. Diễn giải tiếng Việt dành cho đúng phiên này.

## 11. Giới hạn và quyết định chờ duyệt

Chỉ một corpus, ba seed cho B, một seed cho C, LR và quy tắc khởi tạo giữ cố định. Validation được quan sát nhiều lần, chưa có confirmation tách biệt. Không suy rộng ra ngôn ngữ khác, benchmark reasoning hay thời gian huấn luyện dài hơn. Chọn mốc phụ 1.300 và thứ tự chạy ưu tiên theo kế hoạch trước khi xem kết quả. Không đánh giá ý nghĩa thống kê từ nhiều checkpoint cùng seed.

**F chỉ là thiết kế.** [Đề xuất Giai đoạn II](../../docs/phase1_5/stage2_design_proposal.md) mô tả riêng Recursive Transformer, Depth-wise Activation Feedback, Temporal Recirculation và Hybrid Recursive Feedback Transformer. Cần duyệt mô hình, physical/effective depth, quy tắc khởi tạo, state và reset, ablation, đối chứng chi phí, benchmark và ngân sách trước triển khai. Nếu cần xác nhận hiệu ứng LR hoặc thứ hạng dài hạn, chỉ đề xuất một nghiên cứu mới có confirmation độc lập. Không mở rộng pilot, không triển khai kiến trúc mới. **Dừng chờ đánh giá Giai đoạn I.5.**
