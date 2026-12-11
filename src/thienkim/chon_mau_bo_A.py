"""Chọn mẫu bộ A và tạo phiếu rà mù cho người gán nhãn.

Đầu vào: chunks.jsonl, pages.jsonl do src/thienkim/data_thienkim.py sinh ra.
Đầu ra (--out, KHÔNG commit vì chứa chữ trong sách):
  review_sheet.xlsx    phiếu cho người rà (sheet review, ref_pages, codes): nguồn, bản dịch, tham chiếu của đoạn, ô điền có chọn sẵn
  sample_key.csv     bảng khóa mã mục -> ID đoạn, hệ dịch, tầng mẫu (người rà KHÔNG mở file này)
Đầu ra commit được: label/setA_sample.csv (chỉ danh sách ID, không có chữ trong sách, không có mã mục/tầng).

Cách chọn (xem label/huong_dan_ra_bo_A.md mục 2):
  - Chỉ nhánh test_dich (nguồn là chữ Hán tham chiếu, tránh nhiễu OCR); chỉ trang nội dung.
  - Chỉ bản dịch cải tiến (chốt 11/12/2026); mỗi đoạn một mục.
  - Tầng S1: đoạn là ứng viên bịa (không tính đoạn chưa dịch).
  - Tầng S2: chọn ngẫu nhiên trong các đoạn không thuộc S1 (mẫu ngẫu nhiên thật, chọn TRƯỚC S3).
  - Tầng S3: trong các đoạn còn lại, lấy các đoạn LLM gán sơ bộ nghi bịa nhất (--llm, file llm_prelabel.jsonl
    do Gemini 3 Flash sinh, xem kbench/lm18_soloc.py). LLM chỉ dùng để chọn ca, không thay nhãn người.
  - Bỏ các ID dùng làm ví dụ trong hướng dẫn.

Chạy: python src/thienkim/chon_mau_bo_A.py --data D:/lm18_data/thienkim --out D:/lm18_data/thienkim/bo_A \
        --llm D:/lm18_data/thienkim/llm_prelabel.jsonl
"""
import argparse
import csv
import json
import random
from pathlib import Path

from build_thienkim import HE_DUNG, make_id, ref_exact, ref_slice
from phieu_xlsx import write_review_xlsx

SEED = 42
N_S1 = 22  # lấy hết ứng viên (22 đoạn)
N_S2 = 38
N_S3 = 20
# đoạn đã dùng làm ví dụ trong hướng dẫn, không đưa vào mẫu
VI_DU = {"p31|0", "p35|0", "p68|4", "p69|4", "p123|3"}


def ma_ngan(doan_id):
    pid, idx, _ = doan_id.split("|")
    return f"p{pid.rsplit('_p', 1)[1]}|{idx}"


def la_ung_vien(r):
    return r["ung_vien_bia"] and "chua_dich" not in r["co"]


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=".", help="thư mục repo, để ghi label/setA_sample.csv")
    ap.add_argument("--llm", default=None, help="llm_prelabel.jsonl (id theo chuẩn tkA_...), để chọn tầng S3")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in open(data / "chunks.jsonl", encoding="utf-8")]
    pages = {p["page_id"]: p for p in map(json.loads, open(data / "pages.jsonl", encoding="utf-8"))}
    rows = [r for r in rows if r["branch"] == "test_dich" and r["loai"] == "noi_dung"
            and r["he_dich"] in HE_DUNG and ma_ngan(r["id"]) not in VI_DU]
    theo_id = {r["id"]: r for r in rows}

    ids = sorted(theo_id)
    s1 = [i for i in ids if la_ung_vien(theo_id[i])]
    con_lai = [i for i in ids if i not in set(s1)]
    rng = random.Random(SEED)
    chon = [(i, "S1") for i in rng.sample(s1, min(N_S1, len(s1)))] + \
           [(i, "S2") for i in rng.sample(con_lai, min(N_S2, len(con_lai)))]
    if a.llm:
        diem = {}
        for l in open(a.llm, encoding="utf-8"):
            v = json.loads(l)
            diem[v["id"]] = v["score"] if v["hallucination"] else min(v["score"], 49)
        da_chon = {i for i, _ in chon}
        thieu = [i for i in con_lai if make_id(i, "test_dich", theo_id[i]["he_dich"]) not in diem]
        if thieu:
            raise SystemExit(f"llm_prelabel thiếu {len(thieu)} đoạn, chạy lại kbench/lm18_soloc.py cho đủ")
        ung = [i for i in con_lai if i not in da_chon]
        rng.shuffle(ung)  # hòa điểm thì theo thứ tự ngẫu nhiên cố định
        ung.sort(key=lambda i: -diem[make_id(i, "test_dich", theo_id[i]["he_dich"])])
        chon += [(i, "S3") for i in ung[:N_S3]]

    muc = []
    for doan_id, tang in chon:
        r = theo_id[doan_id]
        muc.append({"doan_id": doan_id, "he_dich": r["he_dich"], "tang": tang, "page_id": r["page_id"], "r": r})
    rng.shuffle(muc)  # trộn thứ tự để người rà không đoán được tầng
    for k, m in enumerate(muc, 1):
        m["ma"] = f"A{k:03d}"

    header = ["item_id", "page", "source_zh", "mt", "ref_estimate", "ref_match",
              "label", "severity", "hallucinated_span", "source_evidence", "reason", "other_errors",
              "segment_type", "note"]
    rows = []
    for m in muc:
        r, page = m["r"], pages[m["r"]["page_id"]]
        rows.append([m["ma"], r["page_id"].rsplit("_p", 1)[1], r["zh"], r["vi"], ref_slice(r, page),
                     "exact" if ref_exact(page) else "approx"] + [""] * 8)
    # bản tham chiếu nguyên trang để riêng (mỗi trang 1 dòng) cho phiếu nhẹ
    ref_rows = [(pid.rsplit("_p", 1)[1], pages[pid]["vi_ref"])
                for pid in sorted({m["page_id"] for m in muc}, key=lambda x: int(x.rsplit("_p", 1)[1]))]
    # chỉ một phiếu Excel cho người rà; script tính κ đọc lại file này
    write_review_xlsx(out / "review_sheet.xlsx", header, rows, ref_rows)
    with open(out / "sample_key.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "id", "segment_id", "system", "stratum", "page_id"])
        w.writerows([m["ma"], make_id(m["doan_id"], "test_dich", m["he_dich"]), m["doan_id"], m["he_dich"], m["tang"], m["page_id"]] for m in muc)
    label = Path(a.repo) / "label"
    label.mkdir(exist_ok=True)
    with open(label / "setA_sample.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        # chỉ danh sách ID, không có mã mục và tầng: repo cả nhóm đều xem được, người rà không được biết mục nào là gì
        w.writerow(["id"])
        w.writerows(sorted([make_id(m["doan_id"], "test_dich", m["he_dich"])] for m in muc))

    print(f"S1 có {len(s1)} ID, S2 có {len(con_lai)} ID; chọn {len(chon)} ID -> {len(muc)} mục rà")
    print(f"số trang khác nhau: {len({m['page_id'] for m in muc})}")


if __name__ == "__main__":
    main()
