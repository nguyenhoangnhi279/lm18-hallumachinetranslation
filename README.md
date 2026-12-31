# LM18: Large Language Models for Hallucination Detection in Machine Translation

Đồ án cuối kỳ môn NLP (đề tài LM18). Nhóm so sánh các "máy dò" hallucination trong dịch máy (độ dài, đếm lặp, embedding, LLM làm giám khảo) trên bộ **HalOmi**, rồi thử trên bản dịch Trung→Việt của sách y học cổ truyền *Thiên kim yếu phương* do nhóm xây dựng (bộ **Thiên kim**).

Chỉ chạy suy luận (inference), **không train** (0 lần train). Thí nghiệm chạy trên Kaggle (GPU T4); chưa kiểm tra trên Colab. Riêng `length`, `repeat` và LaBSE trên bộ B chạy trên CPU máy cá nhân, nên không dùng `time_ms` của các file đó để so tốc độ.

- **Tài liệu tham khảo chính**
  - Benkirane et al., 2024: https://aclanthology.org/2024.findings-emnlp.564.pdf
  - Tang et al., 2025: https://aclanthology.org/2025.naacl-long.175.pdf
  - HalOmi (Dale et al., 2023): https://github.com/facebookresearch/stopes/tree/main/demo/halomi
  - Mã của bài 1 (phần kế thừa ghi rõ trong báo cáo): https://github.com/kenza-ily/mt_hallucination_detection
- **Báo cáo, dữ liệu và notebook trên Drive:** _dán link thư mục Drive vào đây khi có_

---

## 1. Cấu trúc thư mục

```
.
├── README.md
├── requirements.txt
├── config/              # ngưỡng và prompt đã khóa trên dev, seed
│   ├── detectors_traditional.yaml   # length, repeat, LaBSE
│   ├── llm_qwen7b_4bit.yaml, llm_qwen7b_prompts.yaml
│   ├── llm_qwen7b_4bit_run.json     # prompt p3_none, ngưỡng, commit, checkpoint
│   └── llm_qwen14b_4bit.yaml, llm_qwen14b_4bit_run.json   # prompt p3_cot1
├── docs/csv.md          # chuẩn file kết quả (CSV)
├── label/               # danh sách ID, nhãn bộ A, danh sách bộ B, hướng dẫn gán nhãn (không có chữ sách)
├── notebooks/           # chạy trên Kaggle, đánh số theo thứ tự (mục 4)
├── results/             # CSV điểm theo ID và bảng tóm tắt (không có văn bản)
└── src/
    ├── build_halomi.py, data_halomi.py   # dựng ID, nhãn, chia dev/test HalOmi
    ├── metrics.py                        # MCC, F1, PR-AUC, AUROC, chọn ngưỡng, bootstrap
    ├── check_csv.py                      # kiểm chuẩn CSV
    ├── detectors/                        # length.py, repeat.py, embedding.py
    ├── thienkim/                         # dựng bộ Thiên kim A và B (README riêng)
    └── checks/                           # kiểm tra dữ liệu/kết quả và chấm điểm (mục 5)
```

LLM nằm trong notebook, không có `llm.py` riêng: Qwen2.5-7B-Instruct 4-bit ở `02`–`05.5`, Qwen2.5-14B-Instruct 4-bit ở `06`–`10`. Thư mục `data/` không được commit.

---

## 2. Chuẩn bị môi trường (Kaggle)

1. *Session options → Accelerator*: GPU T4. Chỉ bật khi chạy mô hình.
2. *Session options → Internet*: **On** (để `git clone`, `pip install`, tải mô hình).
3. *Add-ons → Secrets*: thêm `GITHUB_TOKEN` (quyền Contents read/write). **Không dán token vào code hay commit.**
4. *Add Data*: thêm Kaggle Dataset private của nhóm (dữ liệu hiện ở `/kaggle/input/<tên-dataset>/`).

Ô đầu của mỗi notebook:

```python
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")

!git clone https://{token}@github.com/nguyenhoangnhi279/lm18-hallumachinetranslation.git
%cd lm18-hallumachinetranslation
!pip install -q -r requirements.txt
```

---

## 3. Dữ liệu

**HalOmi** (CC BY-NC 4.0, Dale et al., 2023). Tải bản `halomi_release_v2.zip` từ `https://dl.fbaipublicfiles.com/nllb/halomi_release_v2.zip`, giải nén, đưa `halomi_full.tsv` lên Kaggle Dataset private.

- Chỉ lấy `perturbation == natural` (2.865 cặp). `1_No_hallucination` → nhãn 0; ba lớp còn lại → nhãn 1 (Hallucination).
- **Dev** = hướng `deu_Latn_eng_Latn` và `eng_Latn_deu_Latn`: 301 cặp, 29 cặp dương.
- **Test** = 16 hướng còn lại: **2.564** cặp, 705 cặp dương (27,5%). Bài 1 loại thêm 6 cặp nhạy cảm nhưng không công bố danh sách, nên số của nhóm lệch 6 cặp (bài 1: 2.558).
- ID là `halomi_<số dòng 5 chữ số>` theo thứ tự dòng của `halomi_full.tsv`.

**Thiên kim** (zh→vi). Dữ liệu từ sách *Thiên kim yếu phương (bạch thoại tinh giải)*, NXB Khoa học Kỹ thuật Thiên Tân. **Văn bản sách không đưa lên GitHub** (bản quyền); repo chỉ có ID, nhãn, điểm và mã nguồn. Cách dựng: `src/thienkim/README.md`.

- **Bộ A**: 1.975 đoạn do Qwen2.5-3B-Instruct dịch, Qwen2.5-7B-Instruct 4-bit chỉ viết lại 21 đoạn còn sót chữ Hán (ID đuôi `_impr3`). 80 đoạn được gán nhãn: 18 tầng S1 (bị cờ lặp/dài bất thường), 42 tầng S2 (ngẫu nhiên), 20 tầng S3 (do LLM nghi bịa). **Chỉ dùng S2 để ước lượng**, S1 và S3 được chọn có chủ ý. Nhãn do hai LLM gán (κ giữa hai model 0,856), một thành viên quyết 7 ca (5 ca hai model lệch nhãn, 2 ca ranh giới); xem `label/huong_dan_ra_bo_A.md`.
- **Bộ B**: 50 cặp gốc (dòng Hán của sách và dòng Việt cùng vị trí trong bản tham chiếu do LLM dịch) và 150 bản hỏng tạo bằng quy tắc (`swap`, `clause`, `repeat`), tổng 200 dòng. Là dữ liệu nhân tạo, không so số tuyệt đối với HalOmi hay bộ A.

Dữ liệu có chữ sách nằm trong gói riêng `lm18_thienkim_AB_3112.zip` (thay cho gói 22/12 và 28/12), không nằm trong repo. Giải nén ra ngoài repo sẽ có:

- `bo_A/`: `meta_thienkim_A.csv` (có nhãn), `ids_thienkim_A.txt`, `setA_labels.csv`, `sample_key.csv` (tầng S1/S2/S3), `review_sheet_chot.xlsx`
- `bo_B/`: `meta_thienkim_B.csv`, `ids_thienkim_B.txt`, `setB_variants.csv`, `bo_B_chi_tiet.csv`, `LUAT_LOAI.md`

Trên Kaggle, upload gói này làm Dataset private. Notebook `05`, `05.5`, `09`, `10` tự tìm file cần dùng.

---

## 4. Cách chạy lại kết quả

| Bước | Việc | Ra |
|---|---|---|
| 1 | `src/build_halomi.py` tạo ID, nhãn, chia dev/test; `01_halomi_stats` in bảng thống kê | `label/ids_halomi_*.txt` |
| 2 | Máy dò truyền thống (length, repeat, LaBSE) và các điểm có sẵn của HalOmi, trên dev rồi test: lệnh ở mục 4.1 | `results/halomi_{dev,test}__*.csv`, `config/detectors_traditional.yaml` |
| 3 | LLM trên dev: `02-qwen25-7b-4bit`, `03-qwen25-7b-halomi-dev`, `04-qwen25-7b-withmultipleprompt` (10 prompt, chọn theo MCC trung bình hai hướng dev) | `results/llm_qwen7b_prompt_ranking.csv`, `config/llm_qwen7b_4bit_run.json` (prompt `p3_none`, ngưỡng 5,3125) |
| 4 | Khóa cấu hình, chạy HalOmi test **đúng một lần** (notebook 04) | `results/halomi_test__llm_*.csv` |
| 5 | Thiên kim: `05-qwen25-7b-thienkim-a` cho bộ A, `05.5-qwen25-7b-thienkim-b` cho bộ B; máy dò truyền thống chạy cùng ngưỡng đã khóa (mục 4.1) | `results/thienkim_{A,B}__*.csv` |
| 6 | LLM Qwen2.5-14B (nhánh chạy so sánh kích thước mô hình): `06-qwen25-14b-4bit` (tải model), `07-qwen25-14b-halomi-dev` và `07.5-...-metrics` (10 prompt trên dev), `08-qwen25-14b-halomi-test` (test một lần), `09-qwen25-14b-thienkim-a`, `10-qwen25-14b-thienkim-b` | `results/llm_qwen14b_prompt_ranking.csv`, `config/llm_qwen14b_4bit_run.json` (prompt `p3_cot1`, ngưỡng 0,53125), `results/*__llm_qwen14b_4bit__*.csv` |
| 7 | Kết hợp LaBSE và LLM (thí nghiệm khám phá): `python src/checks/fuse_detectors.py --a labse --b llm_qwen7b_4bit --date <yyyymmdd>` (và `llm_qwen14b_4bit`) | `results/*__fusion_labse_llm_*.csv` |
| 8 | Tính bảng (mục 5) | bảng trong báo cáo |

Quy tắc: prompt và ngưỡng chỉ chọn trên dev; test và Thiên kim chỉ để đo; mỗi máy dò chạy test một lần.

### 4.1. Lệnh chạy máy dò truyền thống

Chạy từ thư mục gốc repo (bash). `TSV` là file HalOmi, `DATA` là thư mục giải nén gói Thiên kim, thay bằng đường dẫn thật. Kết quả ghi vào `rerun/` (không commit) để không lẫn với `results/`.

```bash
TSV=/kaggle/input/lm18-data/halomi_full.tsv
DATA=/kaggle/input/lm18-thienkim

# các điểm có sẵn của HalOmi: BLASER-2 QE, COMET-QE, SONAR, LASER, XNLI, ...
python src/checks/check_pipeline.py baseline --tsv $TSV --out-dir rerun

# ngưỡng đã khóa trên dev, lấy từ config/detectors_traditional.yaml
for run in "length 2.08955223880597" "repeat 1.0" "embedding 0.6147184371948242"; do
  set -- $run
  for s in dev test; do
    python src/detectors/$1.py --tsv $TSV --dataset halomi_$s --ids label/ids_halomi_$s.txt --threshold $2 --out-dir rerun
  done
  for s in A B; do
    python src/detectors/$1.py --meta $DATA/bo_$s/meta_thienkim_$s.csv --dataset thienkim_$s --ids label/ids_thienkim_$s.txt --threshold $2 --out-dir rerun
  done
done
```

Bỏ `--threshold` khi chạy trên dev thì script tự chọn lại ngưỡng theo MCC và in ra. `embedding.py` là LaBSE, nên chạy trên GPU.

---

## 5. Kiểm tra và chấm điểm (`src/checks/`)

Chạy từ thư mục gốc repo.

| Script | Việc |
|---|---|
| `check_data.py` | Kiểm dữ liệu: bảng meta Thiên kim, phiếu rà tay, độ đồng thuận giữa hai bộ nhãn, tập HalOmi |
| `check_detector.py` | Kiểm một file kết quả: tên, cột, đủ ID, dấu của điểm, `pred` khớp một ngưỡng; có `--dev-results` để chứng minh ngưỡng lấy từ dev |
| `check_pipeline.py` | Kiểm đường ống đánh giá; dựng baseline từ các cột điểm có sẵn của HalOmi |
| `check_thresholds.py` | Kiểm file cấu hình ngưỡng (`config/*.yaml`): ngưỡng đúng là điểm MCC cao nhất trên dev và `pred` trên test khớp ngưỡng đó ở mọi dòng |
| `sanity_results.py` | Chẩn đoán dev so với test, tỉ lệ đoán dương so với thật, AUROC theo hướng |
| `make_halomi_table.py` | **Bảng chính HalOmi**: MCC (CI 95% bootstrap theo nhóm nguồn), MCC trung bình theo hướng, F1, AUROC, ms/cặp; `--compare A B` so hai máy dò bằng bootstrap ghép cặp |
| `eval_thienkim.py` | **Bảng Thiên kim A**: AUROC (CI), PR-AUC, P@5, P@10 theo tầng S1/S2/S3 |
| `eval_setB.py` | **Bảng bộ B**: AUROC của từng kiểu lỗi so với cặp gốc, kèm CI và tỉ lệ thắng |
| `eval_bo_B.py` | Tỉ lệ bắt được/báo nhầm ở ngưỡng đã khóa; ghi `results/summary_thienkim_B.csv` |
| `setB_tools.py` | Kiểm cấu trúc bộ B (4 biến thể mỗi gốc, ID, tham số, luật từng kiểu); cần `--meta-b` (có chữ sách) để kiểm văn bản |

### Tính lại các bảng của báo cáo

Chỉ cần các file điểm trong `results/`, không cần GPU. Riêng bảng bộ A cần thêm gói dữ liệu (`DATA` như mục 4.1).

```bash
IDS="--ids-dev label/ids_halomi_dev.txt --ids-test label/ids_halomi_test.txt"

# Bảng HalOmi test (MCC, CI, F1, AUROC, ms/cặp) -> results/summary_halomi_test.csv
python src/checks/make_halomi_table.py $IDS --n-boot 1000

# Bản chọn ngưỡng theo F1 -> results/summary_halomi_test_f1.csv
python src/checks/make_halomi_table.py $IDS --n-boot 1000 --objective f1 --out results/summary_halomi_test_f1.csv

# So ghép cặp hai máy dò, in ở dòng cuối (results/halomi_comparisons.txt)
python src/checks/make_halomi_table.py $IDS --n-boot 1000 --compare fusion_labse_llm_qwen14b_4bit labse

# Bảng bộ B, AUROC theo kiểu lỗi (results/setB_table.txt)
python src/checks/eval_setB.py --variants label/setB_variants.csv --results results/thienkim_B__*.csv

# Bộ B, tỉ lệ bắt được và báo nhầm ở ngưỡng đã khóa -> results/summary_thienkim_B.csv
python src/checks/eval_bo_B.py --ids label/ids_thienkim_B.txt --results "results/thienkim_B__*.csv" --out results/summary_thienkim_B.csv

# Bảng bộ A theo tầng (results/thienkim_A_table.txt), báo cáo dùng dòng S2
python src/checks/eval_thienkim.py --meta $DATA/bo_A/meta_thienkim_A.csv --key $DATA/bo_A/sample_key.csv --key-tier-col stratum \
    --severity label/setA_labels.csv --results results/thienkim_A__*.csv
```

Phải để `--n-boot 1000`, mặc định 500 cho khoảng tin cậy lệch ở số lẻ thứ ba. `ms/cặp` trong bảng là trung vị.

### Kiểm file kết quả và ngưỡng

```bash
python src/checks/check_detector.py --results results/halomi_test__labse__20261217.csv --ids label/ids_halomi_test.txt \
    --dev-results results/halomi_dev__labse__20261213.csv
python src/checks/check_thresholds.py --config config/detectors_traditional.yaml $IDS
python src/checks/setB_tools.py check --variants label/setB_variants.csv --ids label/ids_thienkim_B.txt \
    --goc label/setB_goc_dat.txt --meta-b $DATA/bo_B/meta_thienkim_B.csv
```

---

## 6. Chuẩn file kết quả (CSV)

Một file là một máy dò trên một tập. Tên file: `results/<dataset>__<detector>__<yyyymmdd>.csv`. Cột bắt buộc: `id, dataset, direction, group, detector, score, pred, label`; tùy chọn: `time_ms, model`.

- `score`: điểm nghi ngờ, **cao hơn = nghi hơn** (cosine thì ghi `1 - cosine`).
- `pred`: 1 nếu `score >= ngưỡng chọn trên dev`.
- **Không ghi văn bản nguồn hay bản dịch** vào file kết quả.

Chi tiết: `docs/csv.md`.

---

## 7. Quy ước làm việc

- **Seed:** `42`.
- **Không chỉnh prompt hay ngưỡng trên test hay Thiên kim.**
- **Nhánh:** làm trên `feat/<tên>-<việc>`, mở Pull Request vào `dev`; `dev` gộp vào `main` khi nộp.
- **Notebook:** xóa output trước khi commit.
- **Dữ liệu sách:** không commit (`data/`, `*.tsv`, `*.zip`, `*.xlsx`, `meta_*.csv`). Chỉ commit mã, cấu hình, ID, nhãn và điểm. Trước mỗi commit chạy `git status`, thêm từng file, không dùng `git add .`.
- **Token:** chỉ lấy từ Kaggle Secrets, không dán vào code.

---

## 8. Nguồn và giấy phép

- HalOmi: Dale et al., 2023, https://arxiv.org/abs/2305.11746 (CC BY-NC 4.0).
- Mã bài 1: https://github.com/kenza-ily/mt_hallucination_detection.
- Mô hình và thư viện: `requirements.txt` và mục tài liệu tham khảo của báo cáo.
- Mã nguồn của nhóm dùng cho mục đích học tập. Văn bản sách *Thiên kim yếu phương* thuộc về nhà xuất bản và không được phân phối trong repo này.