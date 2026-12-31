# Bộ Thiên kim (vai Dữ liệu)

Chạy từ thư mục gốc repo, theo thứ tự. Dữ liệu sách nằm ngoài repo (`D:/CV08` là dữ liệu giữa kỳ, `D:/lm18_data` là đầu ra), không đưa lên GitHub.

| Bước | Script | Ra |
|---|---|---|
| 1 | `python src/thienkim/data_thienkim.py --cv08 D:/CV08 --out D:/lm18_data/thienkim` | `pages.jsonl`, `chunks.jsonl` (ghép trang, đoạn, 2 nhánh, 2 hệ dịch, gắn cờ), `can_xem.csv`, `thong_ke.json` |
| 2 | `python src/thienkim/build_thienkim.py --data D:/lm18_data/thienkim --out D:/lm18_data/thienkim` | `label/ids_thienkim_A.txt`, `label/excluded_thienkim_A.csv`, `meta_thienkim_A.csv` (chữ sách, để Kaggle/Drive private) |
| 2b | `python llm_soloc.py llm_input.jsonl llm_prelabel.jsonl` (chạy trong thư mục kbench, Gemini 3 Flash qua Kaggle Benchmarks; input = 502 dòng test_dich của meta_thienkim_A.csv, đổi tên cột src_text→zh, mt_text→mt, ref_text→ref) | `llm_prelabel.jsonl`: nhãn sơ bộ của LLM, chỉ để chọn tầng S3 |
| 3 | `python src/thienkim/chon_mau_bo_A.py --data D:/lm18_data/thienkim --out D:/lm18_data/thienkim/bo_A --llm D:/lm18_data/thienkim/llm_prelabel.jsonl` | `label/setA_sample.csv`, `review_sheet.xlsx` (gửi người rà), `sample_key.csv` (không gửi người rà) |

`phieu_xlsx.py` là hàm ghi phiếu Excel, bước 3 gọi.

**Từ 22/12/2026 dùng bản dịch lần thử 3** (notebook Kaggle `lanhuong071/cv08-test-dich-moi`, `lanhuong071/cv08-test-chuoi-moi`). Bảng trên là cách dựng bản cũ; bản đang dùng chạy như sau, `label/` được ghi lại:

| Bước | Lệnh | Ra |
|---|---|---|
| A1 | `python src/thienkim/dung_lan3.py meta --nguon D:/lm18_data/thienkim_moi/nguon --out D:/lm18_data/thienkim_moi` | `meta_thienkim_A.csv` (1.975 dòng), `ids_thienkim_A.txt`, `excluded_thienkim_A.csv` |
| A2 | `python src/thienkim/dung_lan3.py chon --out D:/lm18_data/thienkim_moi --cu D:/lm18_data/thienkim/chunks.jsonl --llm D:/lm18_data/thienkim_moi/llm_prelabel.jsonl` | `setA_sample.csv`, phiếu 80 mục |
| B1 | `python src/thienkim/build_bo_B.py goc --pages D:/lm18_data/thienkim_moi/pages.jsonl --out <thư mục>` | 70 ứng viên cặp gốc để kiểm nghĩa |
| B2 | `python src/thienkim/build_bo_B.py bien-the --pages D:/lm18_data/thienkim_moi/pages.jsonl --out <thư mục> --giu label/setB_goc_dat.txt` | `meta_thienkim_B.csv` (200 dòng), `ids_thienkim_B.txt`, `setB_variants.csv` |
| Chấm B | `python src/checks/eval_bo_B.py --results "results/thienkim_B__*.csv" --ids label/ids_thienkim_B.txt --out results/summary_thienkim_B.csv` | Bảng so bản hỏng với cặp gốc |

Bộ A chỉ dùng bản dịch cải tiến (Qwen2.5-3B-Instruct dịch, Qwen2.5-7B-Instruct 4-bit viết lại các đoạn còn sót chữ Hán: 21/1.975 đoạn); ID dạng `tkA_p069_s04_dich_impr3`, group `tk_p069`, theo `docs/csv.md`. ID bộ B dạng `tkB_p012_s05_dich_swap`. Cách gán nhãn: `label/huong_dan_ra_bo_A.md`.
