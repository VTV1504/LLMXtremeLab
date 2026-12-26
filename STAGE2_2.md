# LLMXtremeLab · Bàn giao Giai đoạn I đến II.2

- [Giai đoạn I](reports/phase1_final.md) · [I.5](reports/phase1_5/final.md) · [136 checkpoint gốc](reports/checkpoints/index.csv)
- [II.0–II.0B](docs/stage2/baseline_audit.md) · [II.1](docs/stage2/stage2_1_implementation_report.md)
- [Báo cáo II.2](docs/stage2/stage2_2/t1-20261226-1801/final_report.md) · [13 nhiệm vụ](docs/stage2/stage2_2/t1-20261226-1801/progress.md) · [27 checkpoint M1 và log](runs/stage2_2/t1-20261226-1801/)

## Bảo toàn byte khi phục hồi

Repo riêng tư lưu trực tiếp tất cả checkpoint gốc. Hai tệp ZIP trên 100 MiB là bản xuất bổ sung, đặt trong [Releases](https://github.com/VTV1504/LLMXtremeLab/releases/tag/baseline-exports). Muốn đối chiếu toàn bộ snapshot cần cả hai tệp đúng tên trong `runs/checkpoint_exports/`. Không cần giải nén chúng.

Ví dụ phục hồi sang thư mục mới bằng PowerShell trên máy đã có Git và GitHub CLI đăng nhập. Dùng thuộc tính cục bộ để tránh chuyển đổi xuống dòng của hiện vật cũ có hash theo byte. Không ghi đè thư mục nghiên cứu hiện tại.

```powershell
git clone --no-checkout https://github.com/VTV1504/LLMXtremeLab.git LLMXtremeLab-review
Set-Location LLMXtremeLab-review
git config --local core.autocrlf false
Set-Content -Encoding ascii -LiteralPath .git/info/attributes -Value '* -text'
git checkout main
gh release download baseline-exports --dir runs/checkpoint_exports --pattern '*.zip'
python -m t1_analysis.verify
```

Kiểm runtime và package theo [manifest baseline](baseline_manifest.json) và [manifest II.2](docs/stage2/stage2_2/t1-20261226-1801/experiment_manifest.json). Lệnh verify chỉ đọc. Archive là bản chạy đã đóng băng, CLI từ chối ghi đè. Việc chạy nghiên cứu mới cần thư mục và phê duyệt mới.
