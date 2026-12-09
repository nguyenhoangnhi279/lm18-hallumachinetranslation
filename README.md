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
 
## 2. Chuẩn bị môi trường (Colab free)
 
Cấu hình mục tiêu: GPU T4 (~15 GB). LLM ≤ 4B ở độ chính xác thường, hoặc tối đa 7–8B ở dạng 4-bit.
 
Ô đầu tiên của mỗi notebook:
 
```python
from google.colab import drive
drive.mount('/content/drive')
 
from getpass import getpass
token = getpass('GitHub token: ')      # không dán token vào code
!git clone https://{token}@github.com/<USER_HOẶC_ORG>/lm18-mt-hallucination.git
%cd lm18-mt-hallucination
!pip install -q -r requirements.txt
```
 
Thư mục dữ liệu trên Drive (mọi người dùng chung đường dẫn này):
 
```
/content/drive/MyDrive/lm18/
├── data/halomi/        # dữ liệu HalOmi
├── data/thienkim/      # dữ liệu y học (không đưa lên GitHub)
└── results/            # bản sao lưu CSV
```
 
Link thư mục Drive của nhóm: _dán link vào đây_
 
## 3. Tải HalOmi
Dữ liệu HalOmi tải dưới dạng file zip (thư mục `demo/halomi` trên GitHub chỉ chứa code và README, không có dữ liệu):
 
```bash
wget https://dl.fbaipublicfiles.com/nllb/halomi_release_v2.zip
unzip halomi_release_v2.zip      # giải nén ra thư mục data/
```
 
Chép thư mục `data` vào `/MyDrive/lm18/data/halomi/`. File chính là `halomi_full.tsv` (cột chính: `src_lang`, `tgt_lang`, `src_text`, `mt_text`, `class_hall`, `perturbation`, `direction`, cùng các cột điểm có sẵn như `score_labse`, `score_sonar_cosine`, `score_blaser2_qe`). Giấy phép CC-BY-NC 4.0, cần ghi nguồn (Dale et al., 2023).
 
HalOmi **không** có sẵn chia dev/test (README ghi vậy). Nhóm tự chia theo bài 1: dev là hướng DE↔EN (301 cặp), test là 16 hướng còn lại (2.558 cặp); chỉ lấy `perturbation == natural`; gộp các mức bịa ít/vừa/nhiều thành nhãn "Hallucination". **ID** lấy theo số thứ tự dòng của `halomi_full.tsv` (`halomi_<số dòng, 5 chữ số>`), khớp với `row_id` trong các file token của HalOmi
## 4. Cách chạy lại kết quả
 
Điền lại đúng tên file khi code đã có.
 
1. Đọc HalOmi và thống kê dữ liệu: `notebooks/01_halomi_stats.ipynb`
2. MDetector truyền thống (độ dài, lặp, embedding) trên dev → `results/*.csv`
3. LLM trên dev: kiểm tra token nhãn và dấu của điểm; chọn prompt và ngưỡng, lưu vào `configs/`
4. Khóa cấu hình, chạy test **đúng một lần**
5. Chạy trên bộ Thiên kim (A: bản dịch máy thật, B: bản dịch bịa tạo thêm)
6. Tính MCC/F1/PR-AUC/AUROC và bootstrap: `src/metrics.py`
 
## 5. Chuẩn file kết quả (CSV)
 
Mỗi detector xuất một file với các cột:
 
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
 
## 7. Quy ước làm việc chung
 
- **Seed:** dùng một seed duy nhất (`42`) từ `configs/`.
- **Không chỉnh prompt hay ngưỡng trên tập test.** Chọn trên dev (hoặc cross-validation) rồi đo test đúng một lần.
- **Ghi lại phiên bản:** tên checkpoint mô hình, ngày chạy, cấu hình.
- **Nhánh:** làm trên nhánh `feat/<tên>-<việc>`, mở Pull Request vào `main`. Không sửa trực tiếp `main`.
- **Notebook:** xóa output trước khi commit (*Edit → Clear all outputs*).
- **Số lần train:** tối đa 5 (Colab free). Phần bắt buộc chỉ dùng suy luận, không train. Ghi lại mỗi lần train vào `labels/train_log.md`.
- **Dữ liệu sách:** không đưa lên GitHub. Chỉ commit nhãn, ID mẫu và cách tạo.
 
## 8. Lịch và mốc
 
| Mốc | Nội dung |
|---|---|
| 13/12 | Bảng thử trên dev, danh sách ID test, các cặp Thiên kim đầu tiên đã căn |
| 20/12 | Khóa kết quả chính, không chạy thí nghiệm mới |
| 26/12 | Nhờ người ngoài nhóm đọc thử; dọn code, nén lên Drive |
| 27–30/12 | Kiểm tra định dạng ACL, trích dẫn, xuất PDF; nộp chậm nhất tối 30/12 |
| 31/12 | Hạn chót, chỉ dùng làm ngày dự phòng |
 
## 9. Nguồn và giấy phép
 
- HalOmi: Dale et al., 2023. https://arxiv.org/abs/2305.11746
- Mã bài 1: https://github.com/kenza-ily/mt_hallucination_detection (ghi rõ phần kế thừa trong báo cáo)
- Mô hình/thư viện dùng trong đồ án: liệt kê trong `requirements.txt` và trong mục tài liệu tham khảo của báo cáo.
- Giấy phép:
 
