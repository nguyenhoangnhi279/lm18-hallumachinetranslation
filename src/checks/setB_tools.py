"""Kiểm tra bộ B (hallucination tổng hợp) theo đúng cách build_bo_B.py tạo ra nó.

Bộ B: mỗi CẶP GỐC là một dòng chữ Hán và dòng Việt tương ứng trong BẢN THAM CHIẾU của sách (bản người dịch), không phải
bản dịch máy. Ba kiểu bản hỏng, tạo bằng quy tắc:
  swap    giữ bản Việt, thay NGUỒN bằng dòng chữ Hán của trang khác (nguồn không còn khớp bản Việt)
  clause  giữ nguồn, thay một mệnh đề giữa bản Việt bằng mệnh đề của trang khác
  repeat  giữ nguồn, chèn lặp một cụm 4-7 từ của bản Việt thêm 4-10 lần

Hai lệnh:
  check        cấu trúc (4 dòng mỗi gốc, id, tham số) và, nếu có --meta-b, các quy tắc về chữ của từng kiểu bản hỏng
  audit-swap   xuất các swap có cosine cao nhất để đọc tay (swap_review.csv, có chữ sách: không commit)

Ví dụ:
  python src/checks/setB_tools.py check --variants label/setB_variants.csv --ids label/ids_thienkim_B.txt \\
      --goc label/setB_goc_dat.txt --meta-b meta_thienkim_B.csv
  python src/checks/setB_tools.py audit-swap --variants label/setB_variants.csv --meta-b meta_thienkim_B.csv
"""
import argparse
import re
import sys

import pandas as pd

SHORT = re.compile(r"p\d{3}_s\d{2}")
HAN = re.compile(r"[\u3400-\u9fff]")
VARIANTS = ("orig", "clause", "repeat", "swap")


def short(x):
    m = SHORT.search(str(x))
    return m.group(0) if m else None


def han_ratio(s):
    return len(HAN.findall(s)) / max(len(s), 1)


def share(a, b, n=10):
    s = {a[i:i + n] for i in range(len(a) - n + 1)}
    return any(b[i:i + n] in s for i in range(len(b) - n + 1))


def cmd_check(a):
    err, warn = [], []
    v = pd.read_csv(a.variants, dtype=str)
    ids = [l.strip() for l in open(a.ids, encoding="utf-8") if l.strip()]
    if set(v["id"]) != set(ids):
        err.append(f"id trong variants ({len(set(v['id']))}) khác file ids ({len(set(ids))})")
    if len(ids) != len(set(ids)):
        err.append("file ids có id trùng")
    origs = sorted({short(o) for o in v["orig_id"]})
    bad = [o for o in origs if sorted(v[v["orig_id"].map(short) == o]["variant"]) != sorted(VARIANTS)]
    if bad:
        err.append(f"{len(bad)} gốc không đủ đúng 4 biến thể (orig, clause, repeat, swap): {bad[:5]}")
    for _, r in v.iterrows():
        if r["id"] != f"tkB_{short(r['orig_id'])}_dich_{r['variant']}":
            err.append(f"id {r['id']} không đúng dạng tkB_<mã>_dich_<kiểu>")
            break
    print(f"Số gốc: {len(origs)}; số dòng: {len(v)}; nhãn: {len(origs)} không bịa, {len(origs) * 3} bịa")
    if a.goc:
        goc = {l.strip() for l in open(a.goc, encoding="utf-8") if l.strip()}
        out = [o for o in origs if o not in goc]
        if out:
            err.append(f"{len(out)} gốc không nằm trong danh sách gốc đạt: {out[:5]}")
    n = pd.to_numeric(v[v["variant"] == "repeat"]["so_lan_lap_them"], errors="coerce")
    if n.isna().any() or not n.between(4, 10).all():
        err.append("số lần lặp phải nằm trong [4, 10]")
    for k in ("swap", "clause"):
        g = v[v["variant"] == k]
        if g["donor_id"].isna().any():
            err.append(f"biến thể {k} thiếu donor_id")
        if (g["donor_id"].map(short).map(lambda x: x[1:4] if x else "") == g["orig_id"].map(short).map(lambda x: x[1:4])).any():
            err.append(f"biến thể {k} có donor cùng trang với gốc (script quy định khác trang)")
    sw = v[v["variant"] == "swap"].copy()
    sw["cos"] = pd.to_numeric(sw["cosine_nguon"], errors="coerce")
    if sw["cos"].isna().any():
        err.append("swap thiếu cosine_nguon")
    if (sw["cos"] >= 0.5).any():
        err.append("có swap cosine >= 0,5 (script chỉ cho phép dưới 0,5)")
    hi = sw[sw["cos"] >= a.read_cos]
    if len(hi):
        warn.append(f"{len(hi)} swap có cosine >= {a.read_cos} (nguồn thay gần chủ đề nhất theo thiết kế): đọc tay bằng audit-swap")
    if a.meta_b:
        mb = pd.read_csv(a.meta_b, encoding="utf-8-sig", dtype=str).set_index("id")
        for c in ("src_text", "mt_text"):
            if c not in mb.columns:
                err.append(f"meta_b thiếu cột {c}")
        if "src_text" in mb.columns and "mt_text" in mb.columns:
            for o in origs:
                ids_o = {k: f"tkB_{o}_dich_{k}" for k in VARIANTS}
                if any(i not in mb.index for i in ids_o.values()):
                    err.append(f"meta_b thiếu dòng của gốc {o}")
                    continue
                g = lambda k, c: mb.loc[ids_o[k], c]
                so, mo = g("orig", "src_text"), g("orig", "mt_text")
                if g("clause", "src_text") != so or g("repeat", "src_text") != so:
                    err.append(f"gốc {o}: clause và repeat phải giữ nguyên nguồn")
                if g("swap", "src_text") == so:
                    err.append(f"gốc {o}: swap phải đổi nguồn")
                if g("swap", "mt_text") != mo:
                    err.append(f"gốc {o}: swap phải giữ nguyên bản Việt")
                cl, rp = g("clause", "mt_text"), g("repeat", "mt_text")
                if cl == mo or not 0.75 <= len(cl) / max(len(mo), 1) <= 1.25:
                    warn.append(f"gốc {o}: clause không đổi hoặc lệch độ dài quá 25%")
                if not rp.startswith(mo[:10]) or len(rp) <= len(mo):
                    warn.append(f"gốc {o}: repeat không giữ đầu bản Việt hoặc không dài hơn gốc")
                if han_ratio(mo) > 0.02:
                    err.append(f"gốc {o}: bản Việt còn chữ Hán")
                if share(g("swap", "src_text"), so, 10):
                    err.append(f"gốc {o}: nguồn thay chung chuỗi 10 ký tự với nguồn gốc")
                if "label" in mb.columns:
                    for k in VARIANTS:
                        if int(g(k, "label")) != int(k != "orig"):
                            err.append(f"{ids_o[k]}: nhãn sai")
        if a.meta_a:
            ma = pd.read_csv(a.meta_a, encoding="utf-8-sig", dtype=str).set_index("id")
            la = pd.read_csv(a.labels_a, dtype=str) if a.labels_a else None
            lab = {short(i): l for i, l in zip(la["id"], la["label"])} if la is not None else {}
            for o in origs:
                ia = f"tkA_{o}_dich_impr3"
                if ia in ma.index and f"tkB_{o}_dich_orig" in mb.index:
                    same = share(ma.loc[ia, "src_text"], mb.loc[f"tkB_{o}_dich_orig", "src_text"], 15)
                    if same and lab.get(o) == "1":
                        err.append(f"gốc {o}: CÙNG nguồn với đoạn bộ A đã gán HALLUCINATION: bỏ khỏi goc_dat.txt rồi chạy lại build")
                    elif same:
                        print(f"  [thông tin] gốc {o} trùng nguồn với bộ A (nhãn A = {lab.get(o, 'chưa có')})")
                    elif o in lab:
                        print(f"  [thông tin] mã {o} trùng tên với bộ A nhưng KHÁC văn bản: không xung đột")
    for w in warn:
        print("  [CẢNH BÁO]", w)
    for e in err:
        print("  [LỖI]", e)
    print(f"\nTổng: {len(err)} lỗi, {len(warn)} cảnh báo.")
    sys.exit(1 if err else 0)


def cmd_audit_swap(a):
    v = pd.read_csv(a.variants, dtype=str)
    mb = pd.read_csv(a.meta_b, encoding="utf-8-sig", dtype=str).set_index("id")
    sw = v[v["variant"] == "swap"].copy()
    sw["cos"] = pd.to_numeric(sw["cosine_nguon"], errors="coerce")
    sw = sw[sw["cos"] >= a.min_cos].sort_values("cos", ascending=False)
    rows = []
    for _, r in sw.iterrows():
        rows.append({"id": r["id"], "cosine": r["cos"], "donor": r["donor_id"],
                     "nguon_thay": mb.loc[r["id"], "src_text"][: a.cut], "ban_viet": mb.loc[r["id"], "mt_text"][: a.cut],
                     "nguon_goc": mb.loc[r["orig_id"], "src_text"][: a.cut],
                     "nguon_thay_van_dich_dung_ban_viet(co/khong)": ""})
    pd.DataFrame(rows).to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"{len(rows)} swap có cosine >= {a.min_cos} -> {a.out} (có chữ sách: không commit).")
    print("Đọc từng dòng: nếu `nguon_thay` thật ra DỊCH ĐÚNG `ban_viet` thì swap này không phải lỗi, ghi `co` và đổi/loại.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("check")
    c.add_argument("--variants", required=True)
    c.add_argument("--ids", required=True)
    c.add_argument("--goc")
    c.add_argument("--meta-b", help="meta_thienkim_B.csv (có chữ, không commit)")
    c.add_argument("--meta-a", help="meta_thienkim_A.csv, để kiểm tra gốc B có cùng văn bản với đoạn bộ A đã gán nhãn không")
    c.add_argument("--labels-a", help="setA_labels.csv")
    c.add_argument("--read-cos", type=float, default=0.40)
    c.set_defaults(f=cmd_check)
    s = sp.add_parser("audit-swap")
    s.add_argument("--variants", required=True)
    s.add_argument("--meta-b", required=True)
    s.add_argument("--min-cos", type=float, default=0.35)
    s.add_argument("--cut", type=int, default=300)
    s.add_argument("--out", default="swap_review.csv")
    s.set_defaults(f=cmd_audit_swap)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()