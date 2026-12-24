"""Tạo bộ B Thiên kim: cặp gốc khớp nghĩa và 3 kiểu bản hỏng có nhãn biết trước.

Cặp gốc: một dòng chữ Hán + dòng Việt cùng chỉ số trong bản tham chiếu, chỉ lấy trang có số dòng Hán = số dòng Việt.
Bản hỏng, tạo hoàn toàn bằng quy tắc (không dùng LLM), seed cố định:
  swap    giữ bản Việt, thay nguồn bằng dòng khác trang, dài gần bằng (+-15%), chủ đề gần nhất nhưng khác nội dung
  clause  giữ nguồn, thay một mệnh đề giữa bản Việt bằng mệnh đề dài gần bằng của trang khác
  repeat  giữ nguồn, chèn lặp một cụm 4-7 từ của chính bản Việt thêm 4-10 lần
ID: tkB_p<trang>_s<dòng>_dich_<orig|swap|clause|repeat>; group: tk_p<trang>.

Chạy:
  python build_bo_B.py goc      --pages pages.jsonl --out <thư mục>      -> goc_ung_vien.csv (ứng viên cặp gốc, đem đi kiểm nghĩa)
  python build_bo_B.py bien-the --pages pages.jsonl --out <thư mục> --giu goc_dat.txt [--bo hong_loai.txt]
      -> meta_thienkim_B.csv, bo_B_chi_tiet.csv (có chữ sách, chỉ để Drive/Kaggle private)
         ids_thienkim_B.txt, setB_variants.csv (không có chữ sách, đưa lên repo được)
"""
import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

SEED = 42
N_UNG_VIEN, N_GOC = 70, 50
HAN = re.compile(r"[\u3400-\u9fff]")
KIEU = ("orig", "swap", "clause", "repeat")


def dong(t):
    return [x.strip() for x in t.split("\n") if x.strip()]


def tu(t):
    return re.findall(r"\w+", t.lower())


def menh_de(vi):
    """[(đầu, cuối)] các mệnh đề giữa hai dấu câu, không gồm dấu câu và khoảng trắng hai đầu."""
    return [m.span() for m in re.finditer(r"[^\s,;.:!?“”\"()][^,;.:!?“”\"()]*", vi)]


def doc_dong(pages):
    out = []
    for p in map(json.loads, open(pages, encoding="utf-8")):
        if p["loai"] != "noi_dung":
            continue
        zh, vi = dong(p["zh_ref"]), dong(p["vi_ref"])
        if len(zh) == len(vi):
            out += [{"page": p["page"], "seg": k, "zh": z, "vi": v} for k, (z, v) in enumerate(zip(zh, vi))]
    return out


def hop_le(d):
    w = tu(d["vi"])
    lap = max(Counter(zip(w, w[1:], w[2:], w[3:])).values(), default=0)
    md = [b for b in menh_de(d["vi"])[1:] if 6 <= len(tu(d["vi"][b[0]:b[1]])) <= 20]
    return (60 <= len(d["zh"]) <= 200 and not HAN.search(d["vi"]) and lap <= 2 and len(md) >= 1
            and 3.0 <= len(d["vi"]) / len(d["zh"]) <= 5.2)


def chuoi_chung(a, b, n):
    """True nếu a và b có chung một chuỗi dài từ n ký tự."""
    s = {a[i:i + n] for i in range(len(a) - n + 1)}
    return any(b[i:i + n] in s for i in range(len(b) - n + 1))


def chon_goc(kho):
    """Mỗi trang tối đa một cặp gốc, để các cặp độc lập khi bootstrap theo trang."""
    rng = random.Random(SEED)
    theo_trang = {}
    for d in kho:
        theo_trang.setdefault(d["page"], []).append(d)
    goc = [rng.choice(v) for _, v in sorted(theo_trang.items())]
    rng.shuffle(goc)
    return goc[:N_UNG_VIEN]


def tao_swap(g, kho, X, chi_so):
    i = chi_so[g["page"], g["seg"]]
    sim = (X @ X[i].T).toarray().ravel()
    for j in np.argsort(-sim, kind="stable"):
        d = kho[j]
        if (d["page"] != g["page"] and abs(len(d["zh"]) - len(g["zh"])) <= 0.15 * len(g["zh"])
                and sim[j] < 0.5 and not chuoi_chung(d["zh"], g["zh"], 10)):
            return d, round(float(sim[j]), 3)
    raise SystemExit(f"Không tìm được nguồn thay cho trang {g['page']}")


def tao_clause(g, kho, rng):
    """Trả (bản Việt mới, mệnh đề bị thay, mệnh đề mượn, dòng cho mượn)."""
    vi = g["vi"]
    a, b = rng.choice([s for s in menh_de(vi)[1:] if 6 <= len(tu(vi[s[0]:s[1]])) <= 20])
    n, co = len(tu(vi[a:b])), set(tu(vi))
    for d in rng.sample(kho, len(kho)):
        if d["page"] == g["page"]:
            continue
        for x, y in menh_de(d["vi"]):
            m = d["vi"][x:y].strip()
            w = tu(m)
            if abs(len(w) - n) <= max(1, 0.2 * n) and len(set(w) & co) <= 0.4 * len(set(w)):
                hoa = vi[a].isupper()
                m = (m[0].upper() if hoa else m[0].lower()) + m[1:]
                return vi[:a] + m + vi[a:b][len(vi[a:b].rstrip()):] + vi[b:], vi[a:b].strip(), m, d
    raise SystemExit(f"Không tìm được mệnh đề mượn cho trang {g['page']}")


def tao_repeat(g, rng):
    vi = g["vi"]
    a, b = rng.choice([s for s in menh_de(vi) if len(tu(vi[s[0]:s[1]])) >= 4])
    w = vi[a:b].split()
    cum = " ".join(w[-rng.randint(4, min(7, len(w))):]) if len(w) >= 4 else vi[a:b]
    k = rng.randint(4, 10)
    cuoi = a + len(vi[a:b].rstrip())
    return vi[:cuoi] + (", " + cum) * k + vi[cuoi:], cum, k


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["goc", "bien-the"])
    ap.add_argument("--pages", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--giu", help="file mã cặp gốc đạt (mỗi dòng pXXX_sYY)")
    ap.add_argument("--bo", help="file ID bản hỏng bị loại khi kiểm nghĩa (mỗi dòng một ID)")
    a = ap.parse_args()
    out = Path(a.out)
    tat_ca = doc_dong(a.pages)
    kho = [d for d in tat_ca if hop_le(d)]
    goc = chon_goc(kho)
    ma = lambda d: f"p{d['page']:03d}_s{d['seg']:02d}"
    if a.buoc == "goc":
        with open(out / "goc_ung_vien.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ma", "src_text", "mt_text"])
            w.writerows([ma(g), g["zh"], g["vi"]] for g in goc)
        print(f"{len(tat_ca)} dòng, {len(kho)} dòng hợp lệ, {len(goc)} ứng viên cặp gốc")
        return

    giu = {x.strip() for x in open(a.giu, encoding="utf-8") if x.strip()}
    bo = {x.strip() for x in open(a.bo, encoding="utf-8") if x.strip()} if a.bo else set()
    goc = [g for g in goc if ma(g) in giu][:N_GOC]
    X = TfidfVectorizer(analyzer="char", ngram_range=(1, 2)).fit_transform(d["zh"] for d in kho)
    chi_so = {(d["page"], d["seg"]): i for i, d in enumerate(kho)}
    meta, nguon = [], []
    for g in goc:
        rng = random.Random(f"{SEED}-{ma(g)}")
        sw, sim = tao_swap(g, kho, X, chi_so)
        cl, cu, moi, dc = tao_clause(g, kho, rng)
        rp, cum, k = tao_repeat(g, rng)
        goc_id = f"tkB_{ma(g)}_dich_orig"
        ban = {"orig": (g["zh"], g["vi"], "", "", ""), "swap": (sw["zh"], g["vi"], ma(sw), sim, ""),
               "clause": (g["zh"], cl, ma(dc), "", f"«{cu}» -> «{moi}»"), "repeat": (g["zh"], rp, "", k, f"«{cum}» lặp thêm {k} lần")}
        for t in KIEU:
            zh, vi, muon, so, chu = ban[t]
            i = f"tkB_{ma(g)}_dich_{t}"
            if i in bo:
                continue
            meta.append({"id": i, "group": f"tk_p{g['page']:03d}", "direction": "zho_Hans_vie_Latn", "src_text": zh,
                         "mt_text": vi, "label": int(t != "orig"), "branch": "test_dich", "page": g["page"],
                         "seg": g["seg"], "orig_id": goc_id, "variant": t, "donor_id": muon})
            nguon.append({"id": i, "orig_id": goc_id, "variant": t, "donor_id": muon,
                          "cosine_nguon": so if t == "swap" else "", "so_lan_lap_them": so if t == "repeat" else "", "chi_tiet": chu})
    meta.sort(key=lambda r: r["id"])
    nguon.sort(key=lambda r: r["id"])

    def ghi(ten, R, cot):
        with open(out / ten, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cot, extrasaction="ignore")
            w.writeheader()
            w.writerows(R)

    ghi("meta_thienkim_B.csv", meta, list(meta[0]))
    ghi("bo_B_chi_tiet.csv", nguon, list(nguon[0]))
    ghi("setB_variants.csv", nguon, [c for c in nguon[0] if c != "chi_tiet"])
    (out / "ids_thienkim_B.txt").write_text("\n".join(r["id"] for r in meta) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(goc)} cặp gốc, {len(meta)} dòng: {dict(Counter(r['variant'] for r in meta))}")


if __name__ == "__main__":
    main()
