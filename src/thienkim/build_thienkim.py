"""Tạo ID, group và bảng meta cho bộ Thiên kim A (bản dịch máy thật), theo docs/csv.md.

Chạy sau src/thienkim/data_thienkim.py:
    python src/thienkim/build_thienkim.py --data D:/lm18_data/thienkim --out D:/lm18_data/thienkim

Tạo:
    <out>/meta_thienkim_A.csv        bảng meta, CÓ chữ trong sách -> để Kaggle Dataset private / Drive, không lên GitHub
    label/ids_thienkim_A.txt         danh sách ID chuẩn (mọi máy dò chạy đúng danh sách này)
    label/excluded_thienkim_A.csv    đoạn bị loại và lý do (chỉ ID)

Một dòng = một bản dịch của một đoạn, 2 nhánh nguồn. Chỉ lấy hệ dịch cải tiến (chốt 11/12/2026): baseline hỏng
kiểu chép nguyên chữ Hán, gần như không có ca bịa (1 đoạn nghi bịa ở test_dich so với 25 của bản cải tiến).
  branch: test_dich (nguồn là chữ Hán tham chiếu) | test_chuoi (nguồn là OCR voting)
  system: impr = Qwen2.5-3B-Instruct dịch nháp + Qwen2.5-7B-Instruct 4-bit hiệu đính, có bảng thuật ngữ
  (base = Qwen2.5-7B dịch một lượt, vẫn có trong chunks.jsonl, đổi HE_DUNG nếu cần)
  ID: tkA_p<trang 3 số>_s<đoạn 2 số>_<dich|chuoi>_<base|impr>, ví dụ tkA_p069_s04_dich_impr
  group: tk_p<trang 3 số> (bootstrap theo trang)
  pair_ids: với dòng test_chuoi, ID dòng test_dich cùng khoảng chữ Hán (số đoạn hai nhánh có thể lệch)
label, review_1, review_2 để trống cho tới khi rà xong (xem label/huong_dan_ra_bo_A.md).
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

DIRECTION = "zho_Hans_vie_Latn"
HE_DUNG = {"caitien"}  # hệ dịch đưa vào bộ A
SYSTEM = {"baseline": "base", "caitien": "impr"}
LOAI_GIU = {"noi_dung"}  # bìa và mục lục bị loại (lặp hợp lệ, không phải văn bản dịch)


def page_no(page_id):
    return int(page_id.rsplit("_p", 1)[1])


def make_id(segment_id, branch, he_dich):
    """segment_id: '<sách>___p69|4|hash'; branch: 'test_dich'; he_dich: 'baseline' | 'caitien'."""
    pid, idx, _ = segment_id.split("|")
    return f"tkA_p{page_no(pid):03d}_s{int(idx):02d}_{branch.split('_')[1]}_{SYSTEM[he_dich]}"


def ref_exact(page):
    """True nếu trang có số dòng Hán = số dòng Việt, tức ref_slice cắt đúng theo dòng."""
    n = lambda t: sum(1 for x in t.split("\n") if x.strip())
    return n(page["zh_ref"]) == n(page["vi_ref"])


def ref_slice(r, page):
    """Phần bản tham chiếu ứng với đoạn, cắt theo dòng.

    Bản Việt tham chiếu dịch theo dòng của chữ Hán trang. Trang có số dòng Hán = số dòng Việt
    (102/130 trang) thì lấy đúng các dòng Việt cùng chỉ số với các dòng Hán mà đoạn phủ.
    Trang lệch số dòng thì quy đổi chỉ số theo tỷ lệ và chừa thêm 1 dòng mỗi đầu.
    """
    zh = [x for x in page["zh_ref"].split("\n") if x.strip()]
    vi = [x for x in page["vi_ref"].split("\n") if x.strip()]
    if r["zh_start"] is None or not zh or not vi:
        return page["vi_ref"]
    pos, first, last = 0, None, None
    for k, line in enumerate(zh):
        n = len("".join(line.split()))
        if pos < r["zh_end"] and pos + n > r["zh_start"]:
            first = k if first is None else first
            last = k
        pos += n
    if first is None:
        return page["vi_ref"]
    if len(zh) == len(vi):
        a, b = first, last
    else:
        a = max(0, first * len(vi) // len(zh) - 1)
        b = min(len(vi) - 1, -(-(last + 1) * len(vi) // len(zh)))
    return "\n".join(vi[a:b + 1]).strip()


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="thư mục ra của data_thienkim.py")
    ap.add_argument("--out", required=True, help="nơi ghi meta (có chữ trong sách)")
    ap.add_argument("--label-dir", default="label")
    a = ap.parse_args()
    data, out, lab = Path(a.data), Path(a.out), Path(a.label_dir)
    out.mkdir(parents=True, exist_ok=True)
    lab.mkdir(exist_ok=True)

    rows = [json.loads(l) for l in open(data / "chunks.jsonl", encoding="utf-8")]
    pages = {p["page_id"]: p for p in map(json.loads, open(data / "pages.jsonl", encoding="utf-8"))}

    meta, excluded = [], []
    for r in rows:
        if r["he_dich"] not in HE_DUNG:
            continue
        i = make_id(r["id"], r["branch"], r["he_dich"])
        if r["loai"] not in LOAI_GIU:
            excluded.append({"id": i, "reason": r["loai"]})
            continue
        page = pages[r["page_id"]]
        meta.append({"id": i, "group": f"tk_p{page_no(r['page_id']):03d}", "direction": DIRECTION,
                     "src_text": r["zh"], "mt_text": r["vi"], "label": "",
                     "branch": r["branch"], "page": page_no(r["page_id"]), "seg": r["idx"],
                     "ref_text": ref_slice(r, page), "review_1": "", "review_2": "",
                     "system": SYSTEM[r["he_dich"]], "segment_id": r["id"],
                     # dòng test_chuoi: ID các dòng test_dich phủ cùng khoảng chữ Hán (ghép theo vị trí, không theo số đoạn:
                     # 455/500 đoạn khớp 1-1, 45 đoạn trùm 2 đoạn bên kia). Dùng cho câu hỏi đổi nguồn OCR.
                     "pair_ids": ";".join(make_id(d, "test_dich", r["he_dich"]) for d in r.get("doan_dich_trung") or [])})
    meta.sort(key=lambda m: m["id"])
    assert len({m["id"] for m in meta}) == len(meta), "ID trùng"

    with open(out / "meta_thienkim_A.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    with open(lab / "ids_thienkim_A.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(m["id"] for m in meta) + "\n")
    with open(lab / "excluded_thienkim_A.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "reason"])
        w.writeheader()
        w.writerows(sorted(excluded, key=lambda x: x["id"]))

    print(f"giữ {len(meta)} dòng, {len({m['group'] for m in meta})} trang; loại {len(excluded)} dòng "
          f"{dict(Counter(x['reason'] for x in excluded))}")
    print(dict(Counter((m["branch"], m["system"]) for m in meta)))


if __name__ == "__main__":
    main()
