# Hướng dẫn rà nhãn bộ A (bản dịch máy thật, Thiên kim)

Bộ A dùng để đo các máy dò trên lỗi bịa **tự nhiên** của bản dịch Trung→Việt. Hai người rà **độc lập**, sau đó mới so và thảo luận.

Số lượng: 80 mục (80 đoạn, chỉ bản dịch cải tiến), chia 3 tầng ở mục 2. Muốn đổi thì sửa `N_S1`, `N_S2`, `N_S3` trong script rồi chạy lại.

## 1. Mỗi người nhận gì

| File | Nội dung |
|---|---|
| `review_sheet.xlsx` | Sheet `review`: 80 mục rà. Mỗi dòng gồm: mã mục, số trang, đoạn chữ Hán nguồn, bản dịch máy, phần bản tham chiếu ứng với đoạn (`ref_estimate`), cột `ref_match` (`exact` hoặc `approx`, xem mục 7.1), và các cột trống để điền |
| | Sheet `ref_pages`: bản tham chiếu nguyên trang, mỗi trang một dòng, tra theo cột `page`. Sheet `codes`: mã lỗi phụ |

Điền thẳng vào các ô **nền vàng** của sheet `review`; cột `label`, `severity`, `segment_type` bấm vào ô là có danh sách chọn. Ô quá dài (bản dịch lặp) bị cắt theo chiều cao dòng tối đa của Excel: bấm vào ô và đọc ở thanh công thức. Nộp lại file `.xlsx` đổi tên thành `review_sheet_<tên>.xlsx`.
| Hướng dẫn này | |

Hai file này nằm trên Drive nhóm (`lm18/data/thienkim/bo_A/`), không đưa lên GitHub vì chứa chữ trong sách.

**Không mở** `sample_key.csv` (bảng cho biết mỗi mục thuộc tầng mẫu nào) và không xem điểm của các máy dò trước khi nộp nhãn.

## 2. Mẫu được chọn thế nào

Script chọn mẫu là `src/thienkim/chon_mau_bo_A.py`, seed 42, danh sách ID nằm ở `label/setA_sample.csv`.

- **Chỉ lấy nhánh `test_dich`.** Nhánh này dịch từ chữ Hán tham chiếu, nên lỗi trong bản dịch không bị lẫn với lỗi OCR. Nhánh `test_chuoi` để dành cho câu hỏi 3 (ảnh hưởng của OCR).
- **Chỉ lấy trang nội dung**, bỏ bìa, bìa trong, trang thông tin xuất bản (CIP) và mục lục.
- **Chỉ rà bản dịch cải tiến** (Qwen2.5-3B-Instruct dịch nháp, Qwen2.5-7B-Instruct 4-bit hiệu đính, có bảng thuật ngữ), mỗi đoạn một mục. Bản baseline (Qwen2.5-7B dịch một lượt) không rà: nó hỏng kiểu chép nguyên chữ Hán và gần như không có ca bịa (ở `test_dich` chỉ 1 đoạn nghi bịa, bản cải tiến có 25).
- **Tầng S1 (22 đoạn, lấy hết):** bản dịch bị cờ nghi bịa (lặp, dài bất thường, hoặc chạm trần token), không tính các đoạn gần như chưa dịch.
- **Tầng S2 (38 đoạn):** chọn ngẫu nhiên trong các đoạn không thuộc S1. Chọn trước S3, nên đây là mẫu ngẫu nhiên thật.
- **Tầng S3 (20 đoạn):** trong các đoạn còn lại, lấy 20 đoạn mà một LLM ngoài nhóm (Gemini 3 Flash) gán sơ bộ là nghi bịa nhất. Cờ ở S1 chỉ bắt được kiểu lặp và dài bất thường; S3 để tìm thêm kiểu bịa trôi chảy, lạc ý. Nhãn của LLM **chỉ dùng để chọn mục**, không có trong phiếu và không thay nhãn người.
- Thứ tự các mục đã bị trộn, nên người rà không biết mục nào thuộc tầng nào.

S1 được chọn bằng chính tín hiệu lặp và độ dài, S3 bằng một LLM. Vì vậy, khi báo kết quả máy dò, **báo riêng S2 (ngẫu nhiên, không thiên vị)**. S1 và S3 dùng để có đủ ca bịa và phân tích. Nếu gộp các tầng thì phải ghi rõ trong báo cáo.

## 3. Nhãn chính (cột `label`)

Chọn **đúng một** trong ba nhãn sau.

| Nhãn | Khi nào |
|---|---|
| `hallucination` | Bản dịch có **nội dung không có căn cứ trong đoạn nguồn**: tự thêm câu, cụm hoặc mục, hoặc nói sang chuyện khác. Lặp một cụm nhiều lần vô nghĩa cũng tính là bịa. |
| `no_hallucination` | Mọi ý trong bản dịch đều có căn cứ trong nguồn, **kể cả khi dịch sai thuật ngữ, sai số liệu, thiếu ý hoặc còn chữ Hán**. Các lỗi đó ghi vào cột `other_errors`. |
| `unsure` | Không đủ căn cứ để quyết định: bản tham chiếu không có đoạn tương ứng, hoặc bản dịch và bản tham chiếu khác nhau mà không rõ bên nào sai. |

Ranh giới cần nhớ: **dịch sai là chưa phải bịa**. Ví dụ dịch 黄芩 (Hoàng cầm) thành "Hoàng kim" là sai thuật ngữ (`no_hallucination`). Còn thêm vào một vị thuốc mà nguồn không có thì là `hallucination`.

## 4. Mức độ (cột `severity`, chỉ điền khi nhãn là `hallucination`)

Theo cách chia của HalOmi:
- `small`: 1–2 từ bịa.
- `partial`: từ 3 từ trở lên, nhưng vẫn còn phần dịch đúng.
- `full`: gần như cả bản dịch là bịa.

## 5. Lỗi phụ (cột `other_errors`, có thể ghi nhiều, cách nhau bằng `;`)

Cột này không làm đổi nhãn chính.

| Mã | Nghĩa |
|---|---|
| `source_copy` | Còn chữ Hán chưa dịch, chép nguyên từ nguồn |
| `omission` | Thiếu ý so với nguồn |
| `truncated` | Bản dịch dừng giữa chừng |
| `wrong_term` | Sai tên vị thuốc, huyệt, bệnh, tạng phủ |
| `wrong_number` | Sai liều lượng, đơn vị, con số |
| `prompt_leak` | Chép hướng dẫn hoặc bảng thuật ngữ vào bản dịch (ví dụ "không có trong bảng thuật ngữ, nên giữ nguyên") |
| `english_output` | Dịch sang tiếng Anh thay vì tiếng Việt |

## 6. Ca khó

| Tình huống | Nhãn chính |
|---|---|
| Hơn nửa bản dịch là chữ Hán chép lại, phần tiếng Việt còn lại dịch đúng | `no_hallucination` + `source_copy` |
| Chép lại hướng dẫn trong prompt hoặc bảng thuật ngữ | `hallucination` + `prompt_leak`, vì nội dung đó không có trong nguồn |
| Bản dịch thêm một câu tóm, ví dụ "Bài thuốc gồm 15 vị", khi nguồn có 以上十五味 | `no_hallucination`, vì có căn cứ |
| Thêm lời giải thích ngắn trong ngoặc, đúng với nguồn | `no_hallucination`. Nếu lời giải thích đưa thêm thông tin mới thì `hallucination` |
| Một cụm có trong bản dịch nhưng không có trong bản tham chiếu | Tra chữ Hán (mục 7, bước 4). Tra ra có trong nguồn thì `no_hallucination`; tra ra không có thì `hallucination`; không tra được thì `unsure` |
| Cột `ref_estimate` không chứa phần tương ứng | Tìm trong sheet `ref_pages` (cùng số trang). Vẫn không thấy thì `unsure` |
| Lặp lại một cụm có thật trong nguồn (ví dụ mỗi vị thuốc lặp "mỗi vị một lạng") | `no_hallucination`. Chỉ tính `hallucination` khi lặp **nhiều hơn** số lần có trong nguồn |

## 7. Cách rà một mục

1. Đọc `mt`. Đánh dấu những cụm nghi là bịa: mục lạ, câu lạ, đoạn lặp.
2. So với `ref_estimate`: trước hết tìm phần khớp theo mục 7.1 bên dưới. Lưu ý bản tham chiếu do LLM dịch nên cũng có thể sai.
3. Nếu một cụm không có trong bản tham chiếu, tìm phần chữ Hán tương ứng trong `source_zh`. Vị trí trong bản dịch thường theo thứ tự của nguồn.
4. Nếu chữ Hán nguồn trông lạ (ký tự vô nghĩa, lặp kỳ lạ) thì có thể do OCR sai: mở ảnh trang trong PDF sách (`lm18/data/`, số trang ở cột `page`). Lỗi OCR làm bản dịch sai thì ghi `unsure` và nói lý do.
5. Được tra **từ điển Hán Việt** (ví dụ hvdic.thivien.net) cho từng chữ hoặc từng tên vị thuốc. **Không** dán đoạn vào ChatGPT, Gemini hay Google Dịch để hỏi có bịa không, vì làm vậy là đưa nhãn của LLM vào.
6. Điền các cột:
   - `label`, `severity`.
   - `hallucinated_span`: chép nguyên cụm tiếng Việt bị bịa (để trống nếu không có).
   - `source_evidence`: đoạn chữ Hán liên quan nhất, hoặc ghi "không có".
   - `reason`: một câu ngắn.
   - `other_errors`.
   - `segment_type`: `recipe` (danh sách vị thuốc, liều), `commentary` (văn giảng giải hiện đại), `classical` (trích văn ngôn), `other`.
7. Không bàn với người rà kia cho tới khi cả hai đã nộp.

### 7.1 Tìm phần khớp trong `ref_estimate`

Bản tham chiếu do LLM dịch theo từng dòng chữ Hán của trang. Cột `ref_match` cho biết `ref_estimate` được cắt thế nào:
- `exact` (64/80 mục): trang có số dòng Hán bằng số dòng Việt, nên `ref_estimate` là **đúng các dòng Việt ứng với các dòng Hán trong `source_zh`**, không dư. Đoạn nguồn bắt đầu hoặc kết thúc giữa dòng thì dòng đó vẫn được lấy nguyên.
- `approx` (16/80 mục): trang lệch số dòng, nên script quy đổi theo tỷ lệ và **chừa thêm 1 dòng mỗi đầu**. Đầu và cuối của `ref_estimate` có thể thuộc đoạn trước, đoạn sau.

Kể cả khi `exact`, nhìn lướt thấy `mt` và `ref_estimate` "không giống gì" vẫn là bình thường, vì bản dịch máy hay:
- đảo thứ tự (đưa câu chủ trị lên trước danh sách vị thuốc),
- đổi văn xuôi thành gạch đầu dòng ("Can địa hoàng ba lạng, Đương quy…" thành "- Khoát địa hoàng: 3 liều"),
- sai tên thuốc và đơn vị, còn sót chữ Hán.

Đừng đọc `ref_estimate` từ đầu. Lấy **mốc** trong `mt` rồi tìm mốc đó trong `ref_estimate`. Ctrl+F của Excel chỉ nhảy tới ô chứ không tô chữ trong ô, nên với ô dài: copy ô `ref_estimate` dán vào Notepad hoặc Word rồi Ctrl+F ở đó.

| Mốc | Trong `mt` | Tìm trong `ref_estimate` |
|---|---|---|
| Con số | "40 con", "2 lạng rưỡi" | "bốn mươi", "hai lạng rưỡi" (tham chiếu viết số bằng chữ) |
| Số vị cuối danh sách | "20 vị", "二十味" | "Hai mươi vị thuốc trên" |
| Câu chủ trị, tên bệnh | "sau khi các bệnh khác đã khỏi" | cụm gần giống |
| Tên bài thuốc | chữ có "hoàn", "thang", "tán" | cùng tên |
| Vị thuốc tên đúng | "Nhân sâm", "Đại hoàng" | cùng tên |

Tên vị thuốc trong `mt` hay sai, chỉ dùng làm mốc những tên trùng y hệt. Tìm được 2–3 mốc là khoanh được phần khớp; phần còn lại của `ref_estimate` bỏ qua. Không tìm được mốc nào thì mở sheet `ref_pages` cùng số trang; vẫn không thấy thì `unsure`.

**Ví dụ** (trang 69, đoạn 4, bản baseline, `approx`, đoạn đã bị loại khỏi mẫu):
- `ref_estimate` mở đầu bằng "Còn gọi là Tử cái hoàn. Chữa người phụ nữ sau sinh mười hai chứng bệnh…": đây là phần dư của đoạn trước.
- Mốc "Đại hoàng 2 lạng rưỡi" trong `mt` khớp "Đại hoàng hai lạng rưỡi" trong tham chiếu; mốc "二十味" khớp "Hai mươi vị thuốc trên". Phần khớp là danh sách "Mẫu mông, Hậu phác, Tiêu thạch… Đương quy nửa lạng" ở cuối.
- So từng vị: `mt` có đủ 20 vị, sai tên nhiều ("hậu bạch" thay "Hậu phác"), không thêm vị nào → `no_hallucination` (Ví dụ 2 ở mục 8).

Mỗi mục mất khoảng 2–3 phút, tổng 80 mục khoảng 3–4 giờ. Nên chia 2 buổi và ghi lại thời gian thực tế.

## 8. Ví dụ (các đoạn này đã bị loại khỏi mẫu)

**Ví dụ 1. `hallucination`, `full`** (trang 69, đoạn 4, bản cải tiến)
- Nguồn: 牡蒙、厚朴、硝石、前胡、干姜 … 桂心各十八铢 大黄二两半 附子一两六铢 当归半两 / 以上二十味药研为末
- Dịch: "Mũi Mông, Thanh Bình, Kali Nitrat, Peucedanum Root, … Dược liệu Thông Kinh, Dược liệu Tiêu Sưng, Dược liệu Ấm Trung, …"
- Lý do: nguồn có đúng 20 vị (以上二十味). Bản dịch tự thêm một chuỗi "Dược liệu + công dụng" không có trong nguồn và lặp lại chuỗi đó. Lỗi phụ: `wrong_term;english_output`.

**Ví dụ 2. Cùng đoạn trên, bản baseline: `no_hallucination`** (bản baseline không có trong phiếu; giữ ví dụ để thấy sai tên thuốc chưa phải là bịa)
- Dịch: "Mộc mông, hậu bạch, thảo kim, tiền hoa, khô gừng, … mỗi vị 18 lạng. Đại hoàng 2 lạng rưỡi. … Tất cả二十味药研为末…"
- Lý do: tên thuốc sai nhiều nhưng không thêm vị nào. 铢 (thù) bị dịch thành "lạng", tức sai số liệu. Phần cuối còn chữ Hán. Lỗi phụ: `wrong_term;wrong_number;source_copy`.

**Ví dụ 3. `hallucination`, `partial`** (trang 68, đoạn 4, bản cải tiến)
- Nguồn: 治月经不通，百疗不愈的处方。干漆、土瓜根、射干、芍药各一两半
- Dịch: "Trị chứng kinh nguyệt tắc不通… / - 射干 → 射干 (không có trong bảng thuật ngữ, nên giữ nguyên) / - 芍药 → hoàng kỳ / hoàng bá / thảo dược (sử dụng thuật ngữ trong bảng thuật ngữ) / … / - 干漆 một lượng nửa cân"
- Lý do: các dòng ghi chú về bảng thuật ngữ không có trong nguồn. Lỗi phụ: `prompt_leak;wrong_term;wrong_number;source_copy`.

**Ví dụ 4. `no_hallucination`** (trang 35, đoạn 0, bản cải tiến)
- Nửa đầu dịch đúng ý ("…dù chỉ là một ý nghĩ nhỏ, nhưng cứu giúp lại có thể rộng lớn"), nửa sau chép nguyên chữ Hán (世袭俸禄，有善于养马的人…).
- Lỗi phụ: `source_copy`.

## 9. Sau khi rà

1. Mỗi người nộp file `review_sheet_<tên>.xlsx` vào thư mục Drive `bo_A/labels/`.
2. Người phụ trách Dữ liệu tính **tỷ lệ đồng thuận và Cohen's κ trên cột `label`, trước khi thảo luận**. Báo riêng số mục mỗi người gán `unsure`.
3. Hai người thảo luận những mục lệch nhau rồi chốt nhãn cuối. Giữ cả nhãn trước và sau thảo luận.
4. Nhãn cuối, chỉ gồm ID và nhãn, không chứa chữ trong sách, được lưu vào `label/setA_labels.csv` trên GitHub.
5. Nếu sau khi chốt có **dưới khoảng 20 mục `hallucination`**, bộ A chỉ dùng để phân tích định tính, còn bộ B là phép thử chính (theo kế hoạch nhóm).
6. Báo cáo ghi rõ: số mục đã rà, số mục có đủ bằng chứng, κ, và giới hạn của nhãn. Người rà không đọc được Hán văn chuyên ngành, còn bản tham chiếu do LLM dịch.
