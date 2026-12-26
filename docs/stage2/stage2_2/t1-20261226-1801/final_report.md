# II.2 · Huấn luyện có kiểm soát M1

**26/12/2026 · Gate A GO · T1 COMPLETE · Gate C hoàn tất · Không đạt ngưỡng cải thiện khoa học.**

M1 dùng lại hai block ba lượt, có 443.648 tham số. Sau cùng 2.048.000 nhãn mỗi seed, M1 có BPB cao hơn GPT 2 ở cả ba seed. Hiệu ghép cặp GPT 2 trừ M1 trung bình **−0,13203 BPB**, thấp hơn ngưỡng +0,02 đã khóa. Khuyến nghị giữ GPT 2 làm tham chiếu nhẹ và GPT 6 làm tham chiếu lịch sử. Chưa có căn cứ thay hai mốc này bằng M1.

[Tiến độ 13 nhiệm vụ](progress.md) · [Khóa protocol](protocol_lock.md) · [Manifest](experiment_manifest.json) · [Run](../../../../runs/stage2_2/t1-20261226-1801/) · [Hướng dẫn phục hồi](../../../../STAGE2_2.md)

## 1. Câu hỏi và kết quả

Giai đoạn II.1 đã kiểm đúng phép lặp và gradient trên fixture. II.2 kiểm tra hiệu quả trên Tiny Shakespeare với raw byte, context 128, split và loss như I.5. Từng lượt M1 khởi tạo mới với σ projection 0,01. Không chuyển optimizer state hay dùng test cuối. Dùng 55.769 nhãn validation mỗi mốc, CE nat/byte, BPB = CE/ln(2), PPL = exp(CE). Các trung bình được tính riêng sau chuyển đổi từng seed. Δ dương có lợi cho M1.

| Seed | GPT 2 BPB | GPT 6 BPB | M1 CE | M1 BPB | M1 PPL | Δ GPT 2 | Δ GPT 6 | Checkpoint M1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 42 | 2,75618 | 2,84179 | 2,02856 | 2,92659 | 7,6031 | −0,17042 | −0,08480 | [4.000](../../../../runs/stage2_2/t1-20261226-1801/seed42/step-4000/) |
| 43 | 2,77408 | 2,85480 | 2,01589 | 2,90831 | 7,5074 | −0,13424 | −0,05351 | [4.000](../../../../runs/stage2_2/t1-20261226-1801/seed43/step-4000/) |
| 44 | 2,74962 | 2,83162 | 1,96928 | 2,84107 | 7,1655 | −0,09145 | −0,00945 | [4.000](../../../../runs/stage2_2/t1-20261226-1801/seed44/step-4000/) |
| Mean | 2,75996 | 2,84274 | 2,00458 | 2,89199 | 7,4253 | −0,13203 | −0,04926 | 3/3 đủ |

| Mô hình | Tham số | BPB ± SD mẫu | Mean PPL | TFLOP train ước tính/seed | Train s/seed |
|---|---:|---:|---:|---:|---:|
| GPT 2 | 443.648 | 2,75996 ± 0,01266 | 6,77394 | 6,0398 | 151,32 |
| GPT 6 | 1.232.128 | 2,84274 ± 0,01162 | 7,17395 | 17,3141 | 414,97 |
| M1 | 443.648 | 2,89199 ± 0,04504 | 7,42535 | 17,3141 | 400,05 |

- **Cùng tham số và nhãn.** Δ trung bình −0,13203 ± 0,03953, khoảng quan sát [−0,17042, −0,09145]. 0/3 seed cải thiện. Tại bước 1.000, M1 từng nhỉnh hơn GPT 2 về trung bình BPB cùng token. Không thay endpoint 4.000.
- **Cùng sáu lượt block và nhãn.** M1 giảm 63,99% tham số nhưng Δ so với GPT 6 là −0,04926 ± 0,03785, khoảng [−0,08480, −0,00945]. Thời gian train nêu để kiểm kê. Hai harness đo khác nhau và không chạy đồng thời trên cùng điều kiện máy. Chưa kết luận tốc độ, Pareto hoặc hiệu quả bộ nhớ tiến trình từ số tham số.
- **Cùng compute.** GPT 2 cần khoảng 11.467 bước để khớp M1 tại 4.000, trong khi checkpoint gần nhất là 4.000, thiếu 65,12% FLOPs. Không suy ra điểm đồng chi phí tại endpoint. Ở ba cặp lịch sử 400/1.147, 1.000/2.867 và 1.300/3.727, Δ lần lượt −0,28274, −0,51528 và −0,54008 BPB. Cả ba là so sánh phụ với metric đo trực tiếp, không có checkpoint GPT 2 riêng tại các mốc đó. [Chi tiết sai số và từng seed](C2_matched_comparisons.md).
- **Giới hạn.** Ba seed cùng một corpus nhỏ, một LR và số bước hữu hạn. Không có kiểm định ý nghĩa thống kê hay benchmark reasoning. Chưa tách được ảnh hưởng của độ sâu, ràng buộc trọng số, khởi tạo và tối ưu.

![Đường học](figures/comparison.png)

## 2. Vì sao nên xem lại tối ưu hóa

Trên 512 nhãn validation cố định, BPB đọc bằng head cuối tại H1/H2/H3 ở bước 4.000 lần lượt 3,4634 / 3,1852 / 3,1250. Lợi ích biên giảm từ 0,2783 xuống 0,0602 BPB, khác với kết quả toàn validation. Cosine H2→H3 đạt 0,9784, nhưng norm thay đổi tăng từ 12,75 ở vòng 2 lên 13,63 ở vòng 3. Chưa có bằng chứng fixed point. Alignment W1 thấp hơn W2 sau train ở 3/3 seed. Gradient giữa lượt 1 và 3 của W1 gần trực giao trên probe cuối.

9.516/12.000 bước bị clip, gồm 100 bước cuối của mỗi seed. Đỉnh 390,03 trước clip ở bước 37 seed 44 vẫn hữu hạn. Tần suất clip cao và gradient giữa lượt khác hướng là hai dấu hiệu cần khảo sát, chưa xác định nguyên nhân. Không can thiệp gradient hoặc đổi hyperparameter. [Chẩn đoán và dữ liệu nguồn](C3_recursive_dynamics.md).

![Động lực qua từng vòng](figures/dynamics.png)

## 3. Triển khai, kiểm thử và tài nguyên

| Hạng mục | Bằng chứng |
|---|---|
| A1–A2 | [Snapshot 628 tệp](snapshot_II1.json), 136 checkpoint gốc, lịch 0/100/200/300/400/1.000/1.300/2.000/4.000, dấu Δ theo prompt mới |
| A3–A5 | [Adapter và CLI](../../../../t1/), [test](../../../../tests/), [46/46 PASS](logs/A5_1.log). 28 cũ + 8 II.1 + 10 mới. 0 FAIL/SKIP. Recovery trên fixture khớp tuyệt đối |
| B1–B4 | [Hiệu chỉnh](B1_preflight.md), [seed 42](B2_seed42.md), [43](B3_seed43.md), [44](B4_seed44.md). 3 seed tuần tự, 12.000 cập nhật, 6.144.000 nhãn, 27 checkpoint và receipt, không có interruption, 0 probe bị bỏ |
| C1–C4 | [Audit](C1_result_audit.md), [phân tích](../../../../t1_analysis/), [CSV/JSON](metrics/), [hình](figures/), [bàn giao](C4_handover.md). Kiểm 27 bundle và 51 cặp hash stream. Không re-evaluate corpus ở C |
| Lệnh | python -u -m t1.run điều phối B, từng lệnh worker và lệnh kiểm ở [nhật ký](logs/) và báo cáo riêng. CPU FP32 4 luồng, Python 3.12.10, torch 2.10.0+cpu, Windows 11 |

T1 từ B1 đến hết xác minh B4 dùng 1.304,437/2.100 giây, còn 795,563 giây, giữ dự phòng 120 giây. Vòng train cộng 1.200,141 s, CPU 4.691,69 s, overhead 104,296 s bao gồm 47,342 s đánh giá, 1,201 s probe, 5,921 s checkpoint cùng các tác vụ khác. Ước tính dense 51,942 TFLOP train. Peak working set lớn nhất ba worker seed 367,45 MiB. Tại 123 lần theo dõi theo cửa sổ, RAM trống thấp nhất 7,59 GiB và disk trống thấp nhất 86,49 GiB. Toàn thư mục run 141.773.186 byte, trong đó trọng số kèm trạng thái 138.678.939 byte. Không suy ra RAM inference từ working set này.

## 4. Sai lệch, công bố và đề xuất

Chưa có Git khi bắt đầu. Đã tạo [repo GitHub riêng tư](https://github.com/VTV1504/LLMXtremeLab) theo yêu cầu. Giữ byte gốc và SHA của tài liệu, mã, dữ liệu và checkpoint. [Hai ZIP xuất lại](https://github.com/VTV1504/LLMXtremeLab/releases/tag/baseline-exports) ở Releases. Không đưa cache Python, metadata và telemetry công cụ vào kho nghiên cứu. Manifest I.5 và hai prompt được cập nhật so với snapshot lịch sử, đã giải trình ở [A1](A1_audit.md). Không lỗi chặn, không chạy lại seed, không thay đổi kiến trúc.

**Đề nghị PI quyết định tiếp theo.** Trước khi mở Hybrid, ưu tiên đối chiếu R = 1/2/3 theo cả số token và FLOPs, giữ khởi tạo vật lý. Nếu cần tách bất ổn đầu kỳ, đề xuất riêng một đối chứng initialization P và L tại R = 3, giữ LR và clip. Chưa chạy các biến thể, M2/M3, F1/T2/S hay II.3. Không mở test cuối.
