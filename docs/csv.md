# Chuẩn CSV

Trước khi đẩy lên repo, chạy: `python src/check_csv.py <file> --ids labels/ids_<dataset>.txt`.

## Quy tắc
- Một file = **một deteector trên một tập dữ liệu**; một dòng = một cặp (nguồn, bản dịch).
- CSV UTF-8, có dòng tiêu đề. **Không ghi văn bản nguồn/bản dịch** vào file này (văn bản nằm ở bảng meta, nối bằng `id`).
- Mọi detector dùng **cùng danh sách ID** (`labels/ids_halomi_dev.txt`, `ids_halomi_test.txt`).
- Tên file: `results/<dataset>__<detector>__<yyyymmdd>.csv`, ví dụ `results/halomi_dev__length__20261210.csv`.

## Cột

| Cột | Ý nghĩa | Ví dụ |
|---|---|---|
| `id` | ID cặp: `halomi_` + số dòng trong `halomi_full.tsv` (5 chữ số) | `halomi_00042` |
| `dataset` | `halomi_dev`, `halomi_test`, `thienkim_A`, `thienkim_B` | `halomi_dev` |
| `direction` | hướng dịch, **giữ mã của HalOmi (gạch dưới)** | `deu_Latn_eng_Latn` |
| `group` | nhóm để bootstrap, cùng nguồn thì cùng nhóm (HalOmi: `src_` + 8 ký tự md5 của `src_text`; Thiên kim: mã trang) | `src_a1b2c3d4`, `tk_p031` |
| `detector` | tên máy dò, không dấu, không khoảng trắng | `length`, `labse`, `llm_qwen3b` |
| `score` | điểm nghi ngờ, số thực, **cao hơn = nghi hơn**, không để trống | `0.83` |
| `pred` | 0/1/trống: dự đoán theo ngưỡng chọn trên dev (1 = Hallucination) | `1` |
| `label` | 0/1/trống: nhãn thật (chưa có nhãn thì để trống, **không ghi `unk`**) | `0` |
| `time_ms` | *(tùy chọn)* thời gian xử lý một cặp, ms | `12.5` |
| `model` | *(tùy chọn)* tên checkpoint (LLM nên ghi) | `Qwen2.5-3B-Instruct` |

## Hai quy ước dễ sai
1. **Cao = nghi hơn.** Với cosine (càng cao càng giống) ghi `1 - cosine`. Các cột điểm có sẵn của HalOmi (`score_labse`, `score_blaser2_qe`...) đã đảo dấu theo hướng này.
2. **Ngưỡng chỉ chọn trên dev** (`metrics.py` làm việc này), không chọn hay chỉnh trên test.

## Nhãn và chia tập HalOmi (đã khớp dữ liệu thật)
- Chỉ lấy `perturbation == natural` (2.865 dòng).
- `class_hall`: `1_No_hallucination` → `label = 0`; `2_Small_`, `3_Partial_`, `4_Full_hallucination` → `label = 1`.
- Dev = `deu_Latn_eng_Latn` + `eng_Latn_deu_Latn`; test = 16 hướng còn lại.
- `python src/build_halomi.py` tạo ID, `group`, nhãn, bảng meta và danh sách ID.

## Bảng meta (cho phân tích lỗi)
`labels/meta_<dataset>.csv` chứa `id, group, direction, src_text, mt_text, label` và cột riêng của từng tập (HalOmi: `class_hall`; Thiên kim A: `branch, page, seg, ref_text, review_1, review_2`; Thiên kim B: `orig_id, variant, donor_id`). Dữ liệu sách để trong Kaggle Dataset private, không đẩy lên GitHub.

## Ví dụ
```
id,dataset,direction,group,detector,score,pred,label,time_ms,model
halomi_00001,halomi_dev,deu_Latn_eng_Latn,src_a1b2c3d4,length,1.42,0,0,0.1,length-ratio
halomi_00002,halomi_dev,deu_Latn_eng_Latn,src_e5f6a7b8,length,3.80,1,1,0.1,length-ratio
```