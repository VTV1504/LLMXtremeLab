# II.2 · A1 · PASS

2026-12-26T18:02:48+07:00 → 2026-12-26T18:03:25+07:00 · 36.797 s. Ngoài đồng hồ huấn luyện T1.

## Mục tiêu, đầu vào, tiêu chí, lệnh dự kiến và rủi ro

Mục tiêu kiểm nguồn, tính đúng và tài nguyên trước khi khóa protocol. Đầu vào gồm báo cáo, mã, test, manifest I–II.1 và prompt II.2 hiện hành. Dự kiến dùng Get-Content, git status, Python hashlib, zipfile, psutil và unittest cho M1. Yêu cầu SHA-256 khớp hoặc giải thích được thay đổi prompt, 2 block vật lý, 6 lượt, 443.648 tham số, không lỗi test. Rủi ro gồm khác biệt prompt lịch sử, hash xuống dòng và chạy nhầm corpus.


## Thực hiện và bằng chứng

- `python -m t1.audit snapshot` · exit 0 · [log](logs/A1_1.log)
- `python -m unittest -v tests.test_recursive_gpt` · exit 0 · [log](logs/A1_2.log)

Cập nhật [tiến độ](progress.md), báo cáo này và [manifest kèm SHA-256](experiment_manifest.json).

## Kết quả

Đã đọc AGENTS, báo cáo I–II.1, cấu hình, manifest, mã và test bằng Get-Content và Select-String. git status --short trả 128 vì chưa có .git. Trước II.2 có GPT với hai block độc lập đăng ký một lần, gọi lại theo chỉ số, trace chỉ detach bản sao. M1 P=2, L=6, N=443.648. 8/8 PASS gồm strict reference, sharing, tổng gradient, observer, khởi tạo và prefix. Không train.

Đã tạo t1/study.py, actions.py, audit.py và [snapshot hash bất biến](snapshot_II1.json) gồm 628 tệp, 136 checkpoint và 110 thành viên ZIP đúng. So ZIP với thư mục hiện tại có ba thay đổi đã giải thích gồm manifest I.5 đã cập nhật, prompt 2-1 và 2-2 mới. Hash từng bản trong snapshot. Không sửa verifier. CPU FP32 4 luồng, RAM trống 7,53 GiB và disk 71,77 GiB, hai tiến trình Python của phép kiểm. Không có blocker. Tiếp theo khóa protocol.

**Gate A1 · PASS**
