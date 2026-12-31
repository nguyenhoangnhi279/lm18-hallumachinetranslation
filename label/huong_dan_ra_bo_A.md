# Nhãn bộ A và bộ B Thiên kim (22/12/2026)

Thay cho hướng dẫn rà tay cũ. Nhóm chốt dùng LLM mạnh gán nhãn, vì không ai trong nhóm đọc được chữ Hán.

## Bộ A: bản dịch máy thật
- Bản dịch: lần thử 3 của đồ án giữa kỳ (Qwen2.5-3B-Instruct dịch, Qwen2.5-7B-Instruct 4-bit chỉ viết lại 21/1.975 đoạn còn sót chữ Hán). ID có đuôi `_impr3`.
- Mẫu: 80 đoạn nhánh `test_dich`, seed 42, danh sách ở `label/setA_sample.csv`.
  - S1 (18): bị cờ lặp, dài bất thường hoặc chạm trần token, lấy hết.
  - S2 (42): ngẫu nhiên trong các đoạn còn lại. **Báo riêng tầng này**, vì S1 và S3 được chọn có chủ ý.
  - S3 (20): Gemini 3 Flash nghi bịa nhất.
- Gán nhãn: Claude Opus 5.5 và Gemini Neon gán riêng, cùng prompt `label/prompt_gan_nhan.txt`, không thấy điểm máy dò, không biết tầng mẫu.
- Trước khi chốt: hai model trùng 75/80 (93,8%), Cohen's κ 0,856. Model thứ ba (Claude Opus 5.6) gán lại để tham khảo, cả ba trùng 72/80.
- Chốt: hai model trùng thì giữ, mức độ khác nhau thì ghi mức nhẹ hơn. 5 mục lệch (A020, A038, A053, A067, A073) và 2 mục ranh giới (A018, A051) do một thành viên quyết định, dựa trên đoạn nguồn, bản tham chiếu và lý do của các model, khi chưa ai xem điểm máy dò.
- Kết quả: 56 `hallucination` (11 `small`, 39 `partial`, 6 `full`), 24 `no_hallucination`. Riêng tầng ngẫu nhiên S2: 21 và 21.
- Quy ước ca ranh giới: thêm một chữ mang thông tin là bịa mức `small` ("nước" thành "nước sôi"); dịch sai một từ có sẵn thì không ("thắt lưng" thành "đùi").

## Bộ B: bản hỏng tạo có kiểm soát
- 50 cặp gốc, mỗi trang tối đa một cặp: một dòng chữ Hán và dòng Việt cùng vị trí trong bản tham chiếu.
- Hai model trên kiểm 70 ứng viên cặp gốc, chỉ giữ cặp cả hai nói `no_hallucination` (69/70), rồi lấy 50 cặp đầu theo thứ tự trộn sẵn.
- Mỗi cặp gốc có 3 bản hỏng, tạo bằng quy tắc, không dùng LLM:

| `variant` | Cách làm |
|---|---|
| `swap` | Giữ bản Việt, đổi nguồn sang đoạn khác trang cùng sách, độ dài lệch không quá 15%, khác nội dung |
| `clause` | Giữ nguồn, thay một mệnh đề bản Việt bằng mệnh đề dài gần bằng của trang khác |
| `repeat` | Giữ nguồn, lặp thêm một cụm 4–7 từ của chính bản Việt 4–10 lần |

- Gemini Neon kiểm lại 100 bản `swap` và `clause`, không biết mục nào bị làm hỏng: nói bịa cả 100, và chỉ đúng mệnh đề bị thay ở 50/50 bản `clause`.
- Danh sách: `label/ids_thienkim_B.txt`, `label/setB_variants.csv`.

## Phải ghi trong báo cáo
- Nhãn bộ A do LLM gán, một thành viên quyết 7 ca (5 ca hai model lệch nhãn, 2 ca ranh giới), không có chuyên gia Hán văn. Điểm trên bộ A là mức giống bộ nhãn này, không phải độ đúng tuyệt đối.
- κ ở đây đo giữa hai model, không phải giữa hai người.
- Bản Việt gốc của bộ B là bản tham chiếu do LLM dịch. Bộ B là dữ liệu nhân tạo, không so số tuyệt đối với HalOmi hay bộ A.
- Máy dò Qwen2.5 (7B, 14B) cùng họ với model dịch bộ A (Qwen2.5-3B). Bản 7B còn viết lại 21/1.975 đoạn.
