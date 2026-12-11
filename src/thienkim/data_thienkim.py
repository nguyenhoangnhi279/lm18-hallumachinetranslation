"""Ghép 130 trang Thiên kim (bộ A) từ dữ liệu giữa kỳ.

Đầu vào (không có trên GitHub, đặt trên Drive):
  golden/dich_chuan/<sách>.jsonl   {"id", "zh", "vi"}: chữ Hán tham chiếu (HunyuanOCR) + bản Việt tham chiếu (LLM dịch)
  2 hệ dịch (HE_DICH) x 2 nhánh nguồn (test_dich: chữ Hán tham chiếu, test_chuoi: OCR voting):
    <thư mục>/chunks.jsonl         đoạn nguồn; hai hệ dịch dùng chung ID đoạn
    <thư mục>/dich_raw/*.jsonl     {"id", "vi", "hit_max"}: bản dịch máy từng đoạn
  translate-evaluation/out/dich_trang.csv  (tùy chọn) chrF++ từng trang của bản cải tiến

Đầu ra (--out, không commit):
  pages.jsonl    mỗi trang một dòng: nguồn, tham chiếu, hai bản dịch máy, số đo, loại trang
  chunks.jsonl   mỗi đoạn dịch máy một dòng: nguồn, bản dịch, vị trí trong chữ Hán tham chiếu, các cờ
  can_xem.csv    đoạn cần xem/căn tay trước khi rà nhãn, kèm lý do
  thong_ke.json  số liệu tóm tắt

Chạy:
  python src/thienkim/data_thienkim.py --cv08 D:/CV08 --out D:/lm18_data/thienkim
  (Colab) python src/thienkim/data_thienkim.py --cv08 /content/drive/MyDrive/lm18/data/cv08 --out /content/drive/MyDrive/lm18/data/thienkim
"""
import argparse
import csv
import glob
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from rapidfuzz import fuzz
except ImportError:  # chỉ cần cho nhánh test_chuoi
    fuzz = None

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
WS = re.compile(r"\s+")

# ngưỡng gắn cờ (chọn theo phân bố 09/12/2026); đổi ở đây, ghi lại trong báo cáo
CHUA_DICH = 0.5      # tỉ lệ chữ Hán trong bản dịch > ngưỡng: gần như chép nguyên nguồn
RO_HAN = 0.1         # (RO_HAN, CHUA_DICH]: dịch dở, còn sót chữ Hán
LAP = 0.5            # 1 - (số 3-gram khác nhau / tổng 3-gram)
DAI = 2.5            # âm tiết Việt / chữ Hán nguồn, trên ngưỡng: dài bất thường (trung vị ~0.85)
NGAN = 0.4           # dưới ngưỡng (khi đã dịch sạch): ngắn bất thường, nghi bỏ sót
NGUONG_KHOP = 90     # điểm khớp (0-100) của đoạn test_chuoi với chữ Hán tham chiếu
UNG_VIEN_BIA = {"lap", "dai_bat_thuong", "cham_tran_token"}  # xem trước khi rà nhãn


def doc_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def tim_mot(pattern):
    hits = glob.glob(pattern, recursive=True)
    if len(hits) != 1:
        sys.exit(f"Cần đúng 1 file cho {pattern}, thấy {len(hits)}: {hits[:3]}")
    return hits[0]


def so_trang(pid):
    return int(pid.rsplit("_p", 1)[1])


def bo_ws(s):
    return WS.sub("", s)


def la_muc_luc(zh):
    dong = [d for d in zh.splitlines() if d.strip()]
    if not dong:
        return False
    cham = sum(("····" in d) or ("……" in d) or re.search(r"[·…\.]{3,}\s*\d+\s*$", d) is not None for d in dong)
    return dong[0].strip().startswith("目录") or cham / len(dong) > 0.5


def ti_le_lap(vi, n=3):
    tok = vi.split()
    g = [tuple(tok[i:i + n]) for i in range(len(tok) - n + 1)]
    if len(g) < 3 * n:
        return 0.0
    return round(1 - len(set(g)) / len(g), 3)


def do_han(vi, zh):
    """(tỉ lệ chữ Hán trong bản dịch, số âm tiết Việt sạch / số chữ Hán nguồn)."""
    n_han = len(HAN.findall(vi))
    viet = [t for t in vi.split() if not HAN.search(t)]
    tong = n_han + len(viet)
    return (round(n_han / tong, 3) if tong else 0.0,
            round(len(viet) / (len(HAN.findall(zh)) or 1), 2))


def vi_tri(zh_doan, zh_trang):
    """Vị trí đoạn trong chữ Hán tham chiếu (đã bỏ khoảng trắng). Trả (start, end, điểm khớp)."""
    a, b = bo_ws(zh_doan), bo_ws(zh_trang)
    i = b.find(a)
    if i >= 0:
        return i, i + len(a), 100.0
    if fuzz is None or not a:
        return None, None, None
    al = fuzz.partial_ratio_alignment(a, b)
    return al.dest_start, al.dest_end, round(al.score, 1)


# hai hệ dịch của giữa kỳ, cùng cách cắt đoạn (cùng ID đoạn)
HE_DICH = {
    "baseline": "kq_cv08-2-dich-test-{b}",     # Qwen2.5-7B-Instruct dịch một lượt
    "caitien": "cv08-3-dich-test-{b}/out",     # Qwen2.5-3B dịch nháp + Qwen2.5-7B 4-bit hiệu đính, kèm bảng thuật ngữ
}
NHANH = ("dich", "chuoi")  # nguồn: chữ Hán tham chiếu / OCR voting


def doc_nhanh(root, he, b):
    thu_muc = HE_DICH[he].format(b=b)
    chunks = doc_jsonl(tim_mot(str(root / f"**/{thu_muc}/chunks.jsonl")))
    raw = {r["id"]: r for r in doc_jsonl(tim_mot(str(root / f"**/{thu_muc}/dich_raw/*.jsonl")))}
    theo_trang = defaultdict(list)
    for c in chunks:
        pid, idx, _ = c["id"].split("|")
        r = raw[c["id"]]
        theo_trang[pid].append({**c, "idx": int(idx), "vi": r["vi"],
                                "hit_max": str(r.get("hit_max")).lower() == "true"})
    for v in theo_trang.values():
        v.sort(key=lambda x: x["idx"])
    return theo_trang


def gan_co(r, loai):
    ly_do = []
    if r["hit_max"]:
        ly_do.append("cham_tran_token")
    if r["ti_le_lap"] >= LAP:
        ly_do.append("lap")
    if r["ty_le_han"] > CHUA_DICH:
        ly_do.append("chua_dich")
    elif r["ty_le_han"] > RO_HAN:
        ly_do.append("ro_han")
    if loai == "noi_dung" and r["ty_le_han"] <= CHUA_DICH and r["ti_le_dai"] > DAI:
        ly_do.append("dai_bat_thuong")
    if loai == "noi_dung" and r["ty_le_han"] <= RO_HAN and r["ti_le_dai"] < NGAN:
        ly_do.append("ngan_bat_thuong")
    if r["khop_ref"] is not None and r["khop_ref"] < NGUONG_KHOP:
        ly_do.append("lech_nguon_ocr")
    return ly_do


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv08", required=True, help="thư mục gốc dữ liệu giữa kỳ")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, out = Path(a.cv08), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    ref = {r["id"]: r for r in doc_jsonl(tim_mot(str(root / "**/dich_chuan/*.jsonl")))}
    chrf = {}  # chrF++ từng trang của bản cải tiến (translate-evaluation)
    hits = glob.glob(str(root / "**/translate-evaluation/out/dich_trang.csv"), recursive=True)
    if hits:
        with open(hits[0], encoding="utf-8") as f:
            chrf = {r["id"]: r for r in csv.DictReader(f)}

    data = {(he, b): doc_nhanh(root, he, b) for he in HE_DICH for b in NHANH}

    pages, rows, can_xem = [], [], []
    for pid in sorted(ref, key=so_trang):
        zr, vr = ref[pid]["zh"], ref[pid]["vi"]
        # trang 1 bìa, trang 3 bìa trong (tên sách, chủ biên), trang 4 thông tin xuất bản (CIP): không phải văn bản sách
        if la_muc_luc(zr):
            loai = "muc_luc"
        elif so_trang(pid) <= 3:
            loai = "bia"
        elif "在版编目" in zr:
            loai = "cip"
        else:
            loai = "noi_dung"
        trang = {"page_id": pid, "page": so_trang(pid), "loai": loai, "zh_ref": zr, "vi_ref": vr,
                 "n_han_ref": len(HAN.findall(zr))}
        # vị trí nguồn của từng đoạn (không phụ thuộc hệ dịch vì ID đoạn giống nhau)
        vt = {b: {c["id"]: vi_tri(c["zh"], zr) for c in data[("baseline", b)].get(pid, [])} for b in NHANH}
        for b in NHANH:
            ds0 = data[("baseline", b)].get(pid, [])
            trang[f"zh_{b}"] = "\n".join(c["zh"] for c in ds0)
            trang[f"n_doan_{b}"] = len(ds0)
            if pid in chrf:
                trang[f"chrf_caitien_{b}"] = float(chrf[pid][f"chrf_test_{b}"])
        for (he, b), theo_trang in data.items():
            ds = theo_trang.get(pid, [])
            trang[f"vi_{he}_{b}"] = "\n\n".join(c["vi"] for c in ds)
            for c in ds:
                s, e, khop = vt[b][c["id"]]
                ty_le_han, ti_le_dai = do_han(c["vi"], c["zh"])
                r = {"id": c["id"], "he_dich": he, "branch": f"test_{b}", "page_id": pid, "idx": c["idx"],
                     "loai": loai, "zh": c["zh"], "vi": c["vi"], "hit_max": c["hit_max"],
                     "zh_start": s, "zh_end": e, "khop_ref": khop,
                     "ty_le_han": ty_le_han, "ti_le_dai": ti_le_dai, "ti_le_lap": ti_le_lap(c["vi"])}
                if b == "chuoi":  # đoạn test_dich cùng vị trí nguồn (để căn hai nhánh)
                    r["doan_dich_trung"] = [i for i, (s2, e2, _) in vt["dich"].items()
                                            if s is not None and s2 is not None and min(e, e2) - max(s, s2) > 0]
                r["co"] = gan_co(r, loai)
                r["ung_vien_bia"] = bool(UNG_VIEN_BIA & set(r["co"]))
                rows.append(r)
                if r["co"]:
                    can_xem.append({k: r[k] for k in ("id", "he_dich", "branch", "page_id", "loai", "ung_vien_bia",
                                                      "hit_max", "ty_le_han", "ti_le_dai", "ti_le_lap", "khop_ref")}
                                   | {"ly_do": ";".join(r["co"])})
        pages.append(trang)

    with open(out / "pages.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in pages)
    with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    can_xem.sort(key=lambda x: (not x["ung_vien_bia"], so_trang(x["page_id"]), x["he_dich"], x["branch"]))
    with open(out / "can_xem.csv", "w", encoding="utf-8-sig", newline="") as f:
        if can_xem:
            w = csv.DictWriter(f, fieldnames=list(can_xem[0]))
            w.writeheader()
            w.writerows(can_xem)

    def nhom(r):
        return f"{r['he_dich']}/{r['branch']}"
    tk = {"so_trang": len(pages),
          "loai_trang": Counter(p["loai"] for p in pages),
          "so_doan": Counter(nhom(r) for r in rows),
          "doan_can_xem": Counter(nhom(r) for r in rows if r["co"]),
          "ung_vien_bia": Counter(nhom(r) for r in rows if r["ung_vien_bia"]),
          "ung_vien_bia_khong_tinh_chua_dich": Counter(nhom(r) for r in rows
                                                       if r["ung_vien_bia"] and "chua_dich" not in r["co"]),
          "trang_co_ung_vien_bia": len({r["page_id"] for r in rows if r["ung_vien_bia"]}),
          "ly_do": {g: Counter(x for r in rows if nhom(r) == g for x in r["co"]) for g in sorted({nhom(r) for r in rows})},
          "test_chuoi_lech_nguon": sum(1 for r in rows if r["branch"] == "test_chuoi" and r["he_dich"] == "baseline"
                                       and r["khop_ref"] is not None and r["khop_ref"] < NGUONG_KHOP),
          "test_chuoi_khong_co_doan_dich_trung": sum(1 for r in rows if r["branch"] == "test_chuoi"
                                                     and r["he_dich"] == "baseline" and not r["doan_dich_trung"]),
          "nguong": {"chua_dich": CHUA_DICH, "ro_han": RO_HAN, "lap": LAP, "dai": DAI, "ngan": NGAN,
                     "khop": NGUONG_KHOP}}
    with open(out / "thong_ke.json", "w", encoding="utf-8") as f:
        json.dump(tk, f, ensure_ascii=False, indent=2)
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(tk, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
