# LM18: Large Language Models for Hallucination Detection in Machine Translation
 
Đồ án cuối kỳ môn NLP (đề tài LM18). Nhóm so sánh các "máy dò" hallucination trong dịch máy (độ dài, đếm lặp, embedding, LLM làm giám khảo) trên bộ HalOmi, rồi thử trên bản dịch Trung→Việt của sách y học cổ truyền do nhóm xây dựng ở giữa kỳ.
 
- **Tài liệu tham khảo chính:**
  - Benkirane et al., 2024: https://aclanthology.org/2024.findings-emnlp.564.pdf
  - Tang et al., 2025: https://aclanthology.org/2025.naacl-long.175.pdf
  - HalOmi: https://github.com/facebookresearch/stopes/tree/main/demo/halomi
  - Mã của bài 1: https://github.com/kenza-ily/mt_hallucination_detection
  
---
 
## 1. Cấu trúc thư mục
 
```
.
├── README.md
├── requirements.txt
├── configs/            # prompt, ngưỡng chọn trên dev, seed
├── src/
│   ├── utils.py        # đặt seed, đọc/ghi CSV
│   ├── data_halomi.py  # đọc HalOmi, thống kê dữ liệu
│   ├── metrics.py      # MCC, F1, PR-AUC, AUROC, bootstrap ghép cặp
│   └── detectors/      # length.py, repeat.py, embedding.py, llm.py
├── notebooks/          # chạy trên Colab (đánh số theo thứ tự)
├── results/            # CSV điểm theo ID (file nhỏ)
├── labels/             # nhãn rà tay, danh sách ID test, nhật ký gán nhãn
└── data/               # KHÔNG commit (nằm trên Drive)
```
 
Mỗi vai giữ thư mục tương ứng để tránh xung đột khi merge.
 
 
## 2. Chuẩn bị môi trường (Kaggle)
 
Nhóm chạy thí nghiệm trên **Kaggle Notebooks**. Cuối kỳ thử chạy lại một lần trên Colab để chắc.
 
**Thiết lập một lần cho mỗi notebook:**
1. *Session options → Accelerator:* chọn GPU (T4 hoặc P100). Chỉ bật khi cần chạy mô hình, để tiết kiệm giờ GPU của tuần.
2. *Session options → Internet:* bật **On** (cần để `git clone`, `pip install`, tải mô hình; Kaggle có thể yêu cầu xác minh số điện thoại cho tài khoản).
3. *Add-ons → Secrets:* thêm secret tên `GITHUB_TOKEN` (Personal Access Token của GitHub, quyền Contents read/write). Không dán token vào code.
4. *Add Data:* thêm dataset dữ liệu của nhóm (xem mục 4); dữ liệu hiện ở `/kaggle/input/<tên-dataset>/`.
 
**Ô đầu tiên của mỗi notebook:**
 
```python
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
 
!git clone https://{token}@github.com/<USER_HOẶC_ORG>/lm18-mt-hallucination.git
%cd lm18-mt-hallucination
!pip install -q -r requirements.txt
```  

Link thư mục Drive để nộp: _dán link vào đây khi có_
 
## 3. Tải HalOmi và đưa lên Kaggle
 
1. Trong một notebook Kaggle đã bật Internet:
   ```bash
   !wget https://dl.fbaipublicfiles.com/nllb/halomi_release_v2.zip
   !unzip -q halomi_release_v2.zip      # giải nén ra thư mục data/
   ```
2. Tải thư mục `data/` về máy, rồi trên Kaggle: *Datasets → New Dataset* → tên `lm18-data` → **Private** → tải lên `halomi_full.tsv` (và các file khác nếu cần) → *Share* với các bạn trong nhóm.
3. Notebook nào cũng *Add Data* dataset này, đọc ở `/kaggle/input/lm18-data/`.
 
HalOmi **không** có sẵn chia dev/test (README ghi vậy). Nhóm tự chia theo bài 1: dev là hướng DE↔EN (301 cặp), test là 16 hướng còn lại (2.558 cặp, bài 1 loại thêm sáu cặp nhạy cảm nên con số có thể lệch vài cặp); chỉ lấy `perturbation == natural`; gộp các mức bịa ít/vừa/nhiều thành nhãn "Hallucination". **ID** lấy theo số thứ tự dòng của `halomi_full.tsv` (`halomi_<số dòng, 5 chữ số>`), khớp với `row_id` trong các file token của HalOmi.

## 4. Cách chạy lại kết quả
 
Điền lại đúng tên file khi code đã có.
 
1. Đọc HalOmi và thống kê dữ liệu: `notebooks/01_halomi_stats.ipynb`
2. Máy dò truyền thống (độ dài, lặp, embedding) trên dev → `results/*.csv`
3. LLM trên dev: kiểm tra token nhãn và dấu của điểm; chọn prompt và ngưỡng, lưu vào `configs/`
4. Khóa cấu hình, chạy test **đúng một lần**
5. Chạy trên bộ Thiên kim (A: bản dịch máy thật, B: bản dịch bịa tạo thêm)
6. Tính MCC/F1/PR-AUC/AUROC và bootstrap: `src/metrics.py`
 
## 5. Chuẩn file kết quả (CSV)
 
Mỗi máy dò xuất một file với các cột:
 
| Cột | Ý nghĩa |
|---|---|
| `id` | ID cặp câu/đoạn (giống nhau giữa mọi máy dò) |
| `dataset` | `halomi_dev`, `halomi_test`, `thienkim_A`, `thienkim_B` |
| `direction` | hướng dịch (ví dụ `de-en`, `zh-vi`) |
| `detector` | tên máy dò (`length`, `repeat`, `labse`, `llm_qwen...`) |
| `score` | điểm nghi ngờ (cao = nghi hơn) |
| `pred` | nhãn dự đoán theo ngưỡng đã chọn trên dev (1 = Hallucination) |
| `label` | nhãn thật (nếu có) |
 
Tên file: `results/<dataset>__<detector>__<yyyymmdd>.csv`
 
 
## 6. Quy ước làm việc chung
 
- **Seed:** dùng một seed duy nhất (`42`) từ `configs/`.
- **Không chỉnh prompt hay ngưỡng trên tập test.** Chọn trên dev (hoặc cross-validation) rồi đo test đúng một lần.
- **Ghi lại phiên bản:** tên checkpoint mô hình, ngày chạy, cấu hình.
- **Nhánh:** làm trên nhánh `feat/<tên>-<việc>`, mở Pull Request vào `main`. Không sửa trực tiếp `main`.
- **Notebook:** xóa output trước khi commit (*Edit → Clear all outputs*).
- **Số lần train:** tối đa 5 (Colab free). Phần bắt buộc chỉ dùng suy luận, không train. Ghi lại mỗi lần train vào `labels/train_log.md`.
- **Dữ liệu sách:** không đưa lên GitHub. Chỉ commit nhãn, ID mẫu và cách tạo.
 
## 7. Lịch và mốc
 
| Mốc | Nội dung |
|---|---|
| 13/12 | Bảng thử trên dev, danh sách ID test, các cặp Thiên kim đầu tiên đã căn |
| 20/12 | Khóa kết quả chính, không chạy thí nghiệm mới |
| 26/12 | Nhờ người ngoài nhóm đọc thử; dọn code, nén lên Drive |
| 27–30/12 | Kiểm tra định dạng ACL, trích dẫn, xuất PDF; nộp chậm nhất tối 30/12 |
| 31/12 | Hạn chót, chỉ dùng làm ngày dự phòng |
 
## 8. Nguồn và giấy phép
 
- HalOmi: Dale et al., 2023. https://arxiv.org/abs/2305.11746
- Mã bài 1: https://github.com/kenza-ily/mt_hallucination_detection (ghi rõ phần kế thừa trong báo cáo)
- Mô hình/thư viện dùng trong đồ án: liệt kê trong `requirements.txt` và trong mục tài liệu tham khảo của báo cáo.
- Giấy phép:
 
