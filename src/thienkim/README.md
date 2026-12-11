# Bộ Thiên kim (vai Dữ liệu)

Chạy từ thư mục gốc repo, theo thứ tự. Dữ liệu sách nằm ngoài repo (`D:/CV08` là dữ liệu giữa kỳ, `D:/lm18_data` là đầu ra), không đưa lên GitHub.

| Bước | Script | Ra |
|---|---|---|
| 1 | `python src/thienkim/data_thienkim.py --cv08 D:/CV08 --out D:/lm18_data/thienkim` | `pages.jsonl`, `chunks.jsonl` (ghép trang, đoạn, 2 nhánh, 2 hệ dịch, gắn cờ), `can_xem.csv`, `thong_ke.json` |
| 2 | `python src/thienkim/build_thienkim.py --data D:/lm18_data/thienkim --out D:/lm18_data/thienkim` | `label/ids_thienkim_A.txt`, `label/excluded_thienkim_A.csv`, `meta_thienkim_A.csv` (chữ sách, để Kaggle/Drive private) |
| 2b | `python llm_soloc.py llm_input.jsonl llm_prelabel.jsonl` (chạy trong thư mục kbench, Gemini 3 Flash qua Kaggle Benchmarks; input = 502 dòng test_dich của meta_thienkim_A.csv, đổi tên cột src_text→zh, mt_text→mt, ref_text→ref) | `llm_prelabel.jsonl`: nhãn sơ bộ của LLM, chỉ để chọn tầng S3 |
| 3 | `python src/thienkim/chon_mau_bo_A.py --data D:/lm18_data/thienkim --out D:/lm18_data/thienkim/bo_A --llm D:/lm18_data/thienkim/llm_prelabel.jsonl` | `label/setA_sample.csv`, `review_sheet.xlsx` (gửi người rà), `sample_key.csv` (không gửi người rà) |

`phieu_xlsx.py` là hàm ghi phiếu Excel, bước 3 gọi. Hướng dẫn rà: `label/huong_dan_ra_bo_A.md`.

Bộ A chỉ dùng bản dịch cải tiến (Qwen2.5-3B-Instruct nháp + Qwen2.5-7B-Instruct 4-bit hiệu đính); ID dạng `tkA_p069_s04_dich_impr`, group `tk_p069`, theo `docs/csv.md`.
