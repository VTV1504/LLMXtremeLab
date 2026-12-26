# Đề xuất II.2 trình PI · T1 chưa chạy

**Khuyến nghị GO kỹ thuật để xem xét II.2.** M1 thuần đạt kiểm đúng trên CPU. Việc chạy T1 vẫn chờ phê duyệt mới. Xem [bằng chứng](stage2_1_correctness_report.md), [dự toán](stage2_1_resource_estimate.md) và [giới hạn bảo toàn](stage2_1_implementation_report.md).

## Nội dung đề nghị duyệt

1. M1 2 × 3, khởi tạo theo P, ba seed và 4.000 bước/seed theo [giao thức](experiment_protocol.md). [Ma trận](experiment_matrix.md) giữ Δ BPB so GPT 2 cùng token làm chính, so GPT 6 cùng lượt và GPT 2 cùng compute báo riêng. Mốc thực tiễn đề xuất giảm 0,02 BPB, chưa khóa.
2. Trần 35 phút cho toàn T1 gồm evaluation, ghi, xác minh, dừng an toàn. CPU FP32 4 luồng, 2 GiB RAM khả dụng và 1 GiB disk trống lúc bắt đầu. Giữ 27 checkpoint theo lịch. Không dùng ngân sách I.5.
3. Chỉ trước T1, triển khai adapter và test resume bằng mô hình mới và fixture tổng hợp. Kiểm lại nguồn, manifest II.1, phiên bản runtime, stream và CLI ngăn ghi đè. Dùng baseline_manifest và checksum snapshot gốc cho hiện vật nghiên cứu. Lưu hash prompt đang dùng riêng vì nó khác phiên bản trong ZIP I.5. Nếu PI yêu cầu chạy nguyên verifier lịch sử, dùng thư mục snapshot cô lập cho nguồn lịch sử, không thay prompt đang làm việc.

## Thiết kế adapter trên giấy

- Dùng lại Block và thông số GPT qua RecursiveGPT, dữ liệu và evaluate từ baseline. Adapter lấy P để tính tham số, L để tính chi phí. Ghi hash nguồn, seed, cấu hình, lịch p/c/q/R, quy tắc khởi tạo, schema, môi trường, optimizer, giao thức dữ liệu và corpus. Trainer I.5 gắn trực tiếp GPT và dùng layers cho FLOPs nên không gọi nguyên trạng.
- Vòng lặp lấy batch qua cùng công thức offset. Hash starts/X/Y riêng tích lũy, lưu danh sách offset để tái tạo hash. Lưu sau optimizer step, không còn batch dở. Metadata gồm step hoàn thành, next_step = step + 1, nhãn, chi phí, thời gian tích lũy, mốc đã báo và lịch sử. Lưu trọng số, hai moment, counter, nhóm tham số có thứ tự, RNG torch CPU và sampler. Nếu thêm nguồn ngẫu nhiên phải lưu trạng thái đó. Không cache hay trạng thái truyền qua mẫu.
- Tạo thư mục chạy mới độc quyền. Ghi bundle vào thư mục tạm cùng filesystem, flush, fsync, tính SHA-256, đọc kiểm và tạo receipt. Công bố bundle bằng rename nguyên tử không thay đích đã có trên Windows. Khóa người ghi. Bỏ qua bundle tạm chưa hoàn tất khi tìm mốc phục hồi. Không cho phép tiến trình sửa thư mục cũ hay ghi trùng đường dẫn.
- Khôi phục từ bundle hoàn chỉnh, xác minh checksum và schema trước nạp CPU weights_only strict. So cấu hình, phiên bản, key và shape optimizer, số bước, thứ tự tham số, đủ mốc. Tái tạo offset bằng generator riêng, đối chiếu X/Y và hash, sau đó đặt lại RNG cuối cùng. Không khởi tạo lại sau khi restore RNG. Ghi tiếp vào nhánh mới có parent hash.
- Điều kiện chặn trước T1 gồm chạy liền so với dừng giữa chừng trên dữ liệu tổng hợp, khớp tuyệt đối model, optimizer, RNG, sampler, hash, loss và next_step. Thử mất receipt, hỏng byte, đổi config, trùng tên, sai mốc, gián đoạn ghi. Theo dõi thời gian thực, dự báo lại và dừng đúng trần.

**Chưa triển khai** adapter, train, resume, benchmark mới, F1, T2 hay S. Cần PI duyệt độc lập trước khi chuyển giai đoạn.
