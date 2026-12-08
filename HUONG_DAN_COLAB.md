# Hướng dẫn chạy KD v2 trên Google Colab (A100 80GB)

## 1. Đưa code lên Colab: chọn cách nào?

| Cách | Làm thế nào | Ưu | Nhược |
|---|---|---|---|
| **A. GitHub (khuyến nghị)** | Push code lên repo, notebook tự `git clone` | Sửa code xong chỉ cần push, Colab `git pull`; repo chính là thứ ghi trên CV | Phải push trước mỗi lần sửa |
| B. File zip trên Drive | Upload `kd_v2_code.zip` vào `MyDrive/kd_v2/`, đặt `CODE_SOURCE = "zip"` | Không cần git | Sửa code phải nén và upload lại |
| C. Upload thẳng vào Colab | Kéo file vào panel Files | Nhanh cho thử nghiệm | **Mất hết khi phiên kết thúc**, không nên dùng |

Repo `DangShark/Knowledge-Distillation-Qwen2.5` đang public nên Colab clone được mà không cần token.

## 2. Chuẩn bị

1. **GPU A100**: cần Colab Pro / Pro+ hoặc mua compute units (Pay As You Go). Trong notebook:
   `Runtime → Change runtime type → A100 GPU`. Mức tiêu thụ compute units mỗi giờ hiện ở panel tài nguyên của Colab.
2. **Google Drive còn trống ≥ 10GB.** Dữ liệu, model cuối (bf16, ~1GB mỗi model), kết quả và log đều lưu ở `MyDrive/kd_v2/`.
   Checkpoint trung gian để trên ổ local của Colab nên không tốn Drive.
3. (Tùy chọn) HF token trong Colab Secrets (`HF_TOKEN`): model đều public, nhưng token giúp tải ổn định hơn.

## 3. Các bước chạy

1. **Mở notebook**: trên Colab chọn `File → Open notebook → GitHub`, dán
   `DangShark/Knowledge-Distillation-Qwen2.5`, chọn `run_pipeline_colab.ipynb`.
   (Hoặc mở thẳng: `https://colab.research.google.com/github/DangShark/Knowledge-Distillation-Qwen2.5/blob/main/run_pipeline_colab.ipynb`)
2. Đổi runtime sang **A100**.
3. Chạy **phần 0** (cấu hình, cài đặt, unit test) và **phần 1** (smoke test).
   Nếu smoke test lỗi: **dừng lại**, gửi log trong `MyDrive/kd_v2/logs/smoke.log` để sửa, đừng chạy tiếp tốn GPU.
4. Chạy lần lượt phần 2 → 6.

### Chia phiên (Colab có thể ngắt sau vài giờ hoặc khi tab bị đóng)

| Phiên | Phần | Thời gian ước tính (thô) |
|---|---|---|
| 1 | 0, 1, 2, 3 (cài đặt, smoke, baseline, sinh dữ liệu) | ~2–2.5 giờ |
| 2 | 0, 4, 5 (SFT, distill) | ~3–3.5 giờ |
| 3 | 0, 6 (+7 nếu muốn) | ~0.5 giờ (+ 1–2 giờ mỗi phần tùy chọn) |

Mỗi phiên mới: chạy lại **phần 0** (Colab xóa sạch máy sau mỗi phiên), rồi chạy tiếp. Ô nào đã có kết quả trên Drive
sẽ in `đã có, bỏ qua` và chạy qua ngay.

Khả năng chạy tiếp khi bị ngắt:
- **Sinh dữ liệu (phần 3)**: chạy tiếp đúng chỗ dừng.
- **SFT, distill**: không chạy tiếp giữa chừng. Nếu bị ngắt giữa lúc train, xóa thư mục model dở dang trong
  `MyDrive/kd_v2/ckpt/` (ví dụ `ckpt/kd_onpolicy`) rồi chạy lại ô đó.

Giữ tab Colab mở trong lúc chạy. Gói Pro+ có chạy nền (background execution); các gói khác dễ bị ngắt khi đóng tab.

## 4. Xử lý sự cố

| Triệu chứng | Cách xử lý |
|---|---|
| Ô cài đặt báo xung đột phiên bản / vLLM không import được | Notebook tự chuyển sang `BACKEND = "hf"` (chạy đúng nhưng chậm, phần 3 có thể mất nhiều giờ). Gửi lỗi để chỉnh phiên bản vLLM. |
| Lỗi lạ sau khi chạy lại ô cài đặt | `Runtime → Restart session`, rồi chạy lại từ đầu phần 0 |
| `CUDA out of memory` ở distill | Thêm `--batch_size 4 --grad_accum 8 --gen_batch_size 32` vào `KD_RUNS` |
| `CUDA out of memory` ở vLLM | Lỗi do tiến trình trước chưa giải phóng: Restart session rồi chạy lại |
| Drive đầy | Xóa `MyDrive/kd_v2/ckpt/*/best` của các lần chạy hỏng; kiểm tra thùng rác Drive |
| Cảnh báo `incorrect regex pattern ... fix_mistral_regex` | Vô hại: đã kiểm tra tokenize giống hệt tokenizer gốc |

## 5. Kết quả nằm ở đâu, dùng thế nào

- `MyDrive/kd_v2/results/RESULTS.md`: các bảng so sánh (accuracy, CI 95%, chênh lệch, p-value McNemar),
  cả metric `strict` và `lenient`.
- `MyDrive/kd_v2/results/*.jsonl`: từng câu trả lời của từng model (để phân tích lỗi, đưa ví dụ vào báo cáo).
- `MyDrive/kd_v2/ckpt/*/train_log.jsonl`: đường cong train (loss, dev accuracy, độ dài câu sinh ra).

Điền số vào bảng *Experiment plan* trong `README.md`. Một kết quả "đứng vững khi bị hỏi vặn" cần:
1. Model chưng cất thắng baseline Instruct đo **cùng harness**, ở cả `strict` lẫn `lenient`, và cả với baseline 4-shot.
2. Khoảng tin cậy của chênh lệch không chứa 0 (p McNemar < 0.05).
3. Mỗi bước (dữ liệu đa dạng, KD offline, KD on-policy) có dòng riêng so với bước trước.
4. Checkpoint được chọn trên dev, test chỉ chạy một lần.
5. (Nếu còn GPU) seed thứ hai cho kết quả tương tự.
