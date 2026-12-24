"""Dựng bộ A từ bản dịch lần thử 3 (notebook Kaggle cv08-test-dich-moi, cv08-test-chuoi-moi), dùng lại các script có sẵn.

    python src/thienkim/dung_lan3.py meta --nguon <thư mục chứa đầu ra 2 notebook> --out <thư mục dữ liệu>
    python src/thienkim/dung_lan3.py chon --out <thư mục dữ liệu> --cu <chunks.jsonl của bản dịch cũ> --llm <llm_prelabel.jsonl>

ID của bản này có đuôi `_impr3` để không lẫn với bản cũ (`_impr`).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import build_thienkim as b
import data_thienkim as d

b.SYSTEM["caitien"] = "impr3"
REPO = Path(__file__).resolve().parents[2]


def dung_meta(nguon, out):
    d.HE_DICH = {"baseline": "moi-test-{b}", "caitien": "moi-test-{b}"}
    sys.argv = ["data_thienkim", "--cv08", nguon, "--out", out]
    d.main()
    sys.argv = ["build_thienkim", "--data", out, "--out", out, "--label-dir", str(REPO / "label")]
    b.main()


def chon_mau(out, cu, llm):
    import chon_mau_bo_A as c

    def doc(p):
        return [json.loads(x) for x in open(p, encoding="utf-8")]

    def gon(t):
        return re.sub(r"\s", "", t)

    moi = [r for r in doc(Path(out) / "chunks.jsonl")
           if r["branch"] == "test_dich" and r["he_dich"] == "caitien" and r["loai"] == "noi_dung"]
    # bỏ đoạn mới trùng chữ Hán với các ví dụ trong hướng dẫn rà cũ
    vd = {(r["page_id"], gon(r["zh"])) for r in doc(cu) if r["branch"] == "test_dich" and c.ma_ngan(r["id"]) in c.VI_DU}
    bo = {r["id"] for r in moi for p, z in vd if r["page_id"] == p and (gon(r["zh"]) in z or z in gon(r["zh"]))}
    c.VI_DU = {c.ma_ngan(i) for i in bo}
    # bản mới có ít đoạn S1 hơn, phần thiếu bù vào S2
    c.N_S1 = min(c.N_S1, sum(c.la_ung_vien(r) for r in moi if r["id"] not in bo))
    c.N_S2 = 80 - c.N_S3 - c.N_S1
    print(f"bỏ {len(bo)} đoạn ví dụ; S1 {c.N_S1}, S2 {c.N_S2}, S3 {c.N_S3}")
    sys.argv = ["chon_mau", "--data", out, "--out", str(Path(out) / "bo_A"), "--llm", llm, "--repo", str(REPO)]
    c.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["meta", "chon"])
    ap.add_argument("--nguon")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cu")
    ap.add_argument("--llm")
    a = ap.parse_args()
    dung_meta(a.nguon, a.out) if a.buoc == "meta" else chon_mau(a.out, a.cu, a.llm)
