"""Ghi phiếu rà bộ A ra Excel dễ đọc: ngắt dòng, cột rộng vừa, cố định tiêu đề, ô điền tô màu, ô chọn sẵn giá trị."""
import math

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

LABELS = ["hallucination", "no_hallucination", "unsure"]
SEVERITY = ["small", "partial", "full"]
SEGMENT = ["recipe", "commentary", "classical", "other"]
OTHER_ERRORS = [
    ("source_copy", "Còn chữ Hán chưa dịch"),
    ("omission", "Thiếu ý so với nguồn"),
    ("truncated", "Bản dịch dừng giữa chừng"),
    ("wrong_term", "Sai tên vị thuốc, huyệt, bệnh, tạng phủ"),
    ("wrong_number", "Sai liều lượng, đơn vị, con số"),
    ("prompt_leak", "Chép hướng dẫn hoặc bảng thuật ngữ vào bản dịch"),
    ("english_output", "Dịch sang tiếng Anh"),
]
# độ rộng cột (đơn vị Excel) và có phải ô người rà điền không
COLS = {
    "item_id": (8, False), "page": (6, False), "source_zh": (34, False), "mt": (55, False),
    "ref_estimate": (55, False), "ref_match": (9, False),
    "label": (17, True), "severity": (10, True), "hallucinated_span": (28, True),
    "source_evidence": (22, True), "reason": (28, True), "other_errors": (22, True),
    "segment_type": (13, True), "note": (22, True),
}
MAX_ROW_PT = 409  # trần chiều cao dòng của Excel

HEAD_FILL = PatternFill("solid", fgColor="1F4E78")
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")
BAND_FILL = PatternFill("solid", fgColor="F2F2F2")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WRAP = Alignment(wrap_text=True, vertical="top")


def _so_dong(text, width):
    """Ước lượng số dòng hiển thị khi ngắt dòng; chữ Hán rộng gấp đôi chữ Latin."""
    n = 0
    for line in str(text).split("\n"):
        w = sum(2 if ord(ch) > 0x2E80 else 1 for ch in line)
        n += max(1, math.ceil(w / (width * 1.15)))
    return n


def _tieu_de(ws, header, freeze="C2"):
    for j, h in enumerate(header, 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = HEAD_FILL
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        c.border = BORDER
    ws.row_dimensions[1].height = 22
    ws.freeze_panes = freeze  # đặt đúng một lần: đặt lại sinh pane trùng, Excel báo file hỏng


def write_review_xlsx(path, header, rows, ref_rows):
    wb = Workbook()
    ws = wb.active
    ws.title = "review"
    _tieu_de(ws, header)
    for j, h in enumerate(header, 1):
        ws.column_dimensions[get_column_letter(j)].width = COLS[h][0]
    for i, row in enumerate(rows, 2):
        cao = 1
        for j, (h, v) in enumerate(zip(header, row), 1):
            c = ws.cell(row=i, column=j, value=int(v) if h == "page" else v)
            c.alignment = WRAP
            c.border = BORDER
            if COLS[h][1]:
                c.fill = INPUT_FILL
            elif i % 2:
                c.fill = BAND_FILL
            if v:
                cao = max(cao, _so_dong(v, COLS[h][0]))
        ws.row_dimensions[i].height = min(MAX_ROW_PT, 15 * cao + 4)
    ws.auto_filter.ref = f"A1:{get_column_letter(len(header))}{len(rows) + 1}"

    last = len(rows) + 1
    for h, vals in [("label", LABELS), ("severity", SEVERITY), ("segment_type", SEGMENT)]:
        col = get_column_letter(header.index(h) + 1)
        dv = DataValidation(type="list", formula1='"' + ",".join(vals) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="Sai giá trị", error="Chọn trong danh sách")
        dv.add(f"{col}2:{col}{last}")
        ws.add_data_validation(dv)

    rp = wb.create_sheet("ref_pages")
    _tieu_de(rp, ["page", "ref_page"], freeze="A2")
    rp.column_dimensions["A"].width = 6
    rp.column_dimensions["B"].width = 140
    for i, (page, text) in enumerate(ref_rows, 2):
        rp.cell(row=i, column=1, value=int(page)).alignment = WRAP
        c = rp.cell(row=i, column=2, value=text)
        c.alignment = WRAP
        rp.row_dimensions[i].height = min(MAX_ROW_PT, 15 * _so_dong(text, 140) + 4)

    ma = wb.create_sheet("codes")
    _tieu_de(ma, ["other_errors", "nghĩa"], freeze="A2")
    ma.column_dimensions["A"].width = 18
    ma.column_dimensions["B"].width = 60
    for i, (k, v) in enumerate(OTHER_ERRORS, 2):
        ma.cell(row=i, column=1, value=k)
        ma.cell(row=i, column=2, value=v)
    ma.cell(row=len(OTHER_ERRORS) + 3, column=1,
            value="Nhiều lỗi thì ghi cách nhau bằng dấu ; ví dụ: wrong_term;source_copy")
    wb.save(path)
