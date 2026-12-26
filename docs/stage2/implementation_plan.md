# 2-0a · Kế hoạch thay đổi tối thiểu cho Giai đoạn II

**Trạng thái ngày 25/12/2026** — Chỉ lập phương án. [Kết quả kiểm kê](baseline_audit.md) và [phân tích bài báo](recirculation_paper_analysis.md) là căn cứ. Chưa bắt đầu prompt 2-1.

## Quyết định kiến trúc đề nghị

Giữ nguyên package gpt_baseline, toàn bộ cấu hình, nguồn, checkpoint và trình kiểm chứng I/I.5. Đặt mã thử nghiệm tương lai trong package riêng. Dùng lại ModelConfig, Block, embedding, head, data và hàm đánh giá khi hợp đồng đầu ra trùng. Không đổi nghĩa trường layers của GPT. Không dùng Trainer I.5 nguyên trạng cho kiến trúc mới vì mã xác minh và công thức chi phí đang giả định mọi block độc lập.

| Thứ tự sau phê duyệt | Thay đổi nhỏ nhất | Điều kiện nghiệm thu |
|---|---|---|
| 1. Đường tương đương | Wrapper nhận model đã nạp strict. Tách embedding, duyệt từng đối tượng blocks và dùng lại norm cùng token.weight. API mặc định trả logits, trace là tùy chọn | R = 1 trùng GPT ở độ sâu tương ứng, không đổi state_dict. Giữ lỗi khi T ngoài 1…128 |
| 2. Recursion thuần | Cấu hình p, c, R. Chỉ đăng ký từng block một lần. Lịch thực thi chứa chỉ số tham chiếu. Khởi đầu p = 0, c = 2, R = 3. Không dùng cache hay feedback | Đúng 443.648 tham số, sáu lượt block, mỗi block ba lần. Tách kiểm gradient trước clip, mask và seed |
| 3. Quan sát | Thu thập theo sample, vị trí, outer step, inner step, block vật lý và block hiệu dụng. Ghi norm đầu vào/ra, tỷ số residual, cosine, trạng thái hữu hạn và norm gradient. Mặc định chỉ lưu thống kê | Bật/tắt trace không đổi logits, gradient, RNG hay số tham số. Chỉ detach bản quan sát. Tháo hook sau mỗi lần gọi kể cả khi lỗi |
| 4. Đánh giá inference | Tách lịch depth-wise và lịch temporal. Thử đường tính lại prefix với T nhỏ trước, sau đó mới tối ưu cache. Không sửa forward của GPT cũ | [Kiểm đúng theo cơ chế](hybrid_risk_assessment.md), đối chiếu logits từng bước và chi phí trước khi đánh giá toàn tập |
| 5. Huấn luyện có kiểm soát | Adapter riêng ghi nhận optimizer, RNG, sampler, seed, config, phiên bản, hash, lịch gọi, số nhãn, thời gian, RAM, FLOPs và checkpoint theo mốc. Chỉ lưu ở ranh giới batch độc lập | Khôi phục chính xác trên fixture, chặn ghi đè. Xác minh stream theo seed. Chỉ chạy đợt được duyệt |
| 6. Hybrid và benchmark | Chọn từ [tám nhóm](hybrid_architecture_design.md) và [ma trận](hybrid_experiment_matrix.md) khi có bằng chứng đủ để biện minh chi phí | Bộ sinh có oracle kiểm tay, tách cấu trúc và khóa tiêu chí trước chạy. Không thay corpus baseline |

Với tham số dùng chung θ, gradient bằng tổng đóng góp từ từng lần gọi, bao gồm mọi đường qua residual. Không chia thêm cho R. Giữ một lần zero_grad, backward, clip và step cho mỗi batch. Đối chiếu ban đầu với mô hình trải phẳng có trọng số bằng nhau và dropout tắt. Không chuyển optimizer state của GPT 6 sang Core hai block.

## Điểm cần duyệt

Đề nghị duyệt **riêng bước 1–3 và kiểm thử nhỏ của M1** trước. Cần chốt quy tắc khởi tạo theo độ sâu vật lý, giới hạn sai số và phạm vi fixture. Đợt F1, T1, T2 và S cần quyết định riêng về chi phí, điểm đo, lịch feedback, benchmark và dữ liệu. Không mặc định cấp quyền chạy khi duyệt thiết kế. Không triển khai Adaptive Halting, Quantization hay chuyển sang giai đoạn sau.
