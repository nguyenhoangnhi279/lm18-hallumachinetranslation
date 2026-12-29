"""Kiểm tra DỮ LIỆU (dành cho bạn Dữ liệu và lead).

    python src/checks/check_data.py thienkim --meta meta_thienkim_A.csv [--review review_sheet.xlsx] [--ids label/ids_thienkim_A.txt]
    python src/checks/check_data.py agree --a review_sheet_A.xlsx --b review_sheet_B.xlsx
    python src/checks/check_data.py halomi --tsv halomi_full.tsv [--ids-dev label/ids_halomi_dev.txt --ids-test label/ids_halomi_test.txt]

LỖI = phải sửa (script thoát mã 1). CẢNH BÁO = cần xem lại nhưng không chặn.
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ID_RE = re.compile(r"^tk[AB]_p(\d{3})_s(\d{2})_(dich|chuoi)_\w+$")
LABELS = {"hallucination", "no_hallucination", "unsure"}
SEVERITY = {"small", "partial", "full"}
FORBIDDEN_COL = re.compile(r"tier|tang|tầng|score|điểm|diem|stratum|sample_key", re.I)


class Report:
    def __init__(self):
        self.errors, self.warnings = [], []

    def err(self, msg): self.errors.append(msg); print("  [LỖI]", msg)
    def warn(self, msg): self.warnings.append(msg); print("  [CẢNH BÁO]", msg)
    def ok(self, msg): print("  [ok]", msg)

    def finish(self):
        print(f"\nTổng: {len(self.errors)} lỗi, {len(self.warnings)} cảnh báo.")
        sys.exit(1 if self.errors else 0)


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def check_review_rows(r, rep, name):
    """Kiểm tra các dòng đã điền của một phiếu rà."""
    filled = r[r["label"].notna()]
    rep.ok(f"{name}: đã điền {len(filled)}/{len(r)} mục")
    bad = filled[~filled["label"].isin(LABELS)]
    if len(bad):
        rep.err(f"{name}: {len(bad)} mục có `label` ngoài {sorted(LABELS)}: {bad['item_id'].tolist()[:5]}")
    hall = filled[filled["label"] == "hallucination"]
    no_sev = hall[hall["severity"].isna() | ~hall["severity"].isin(SEVERITY)]
    if len(no_sev):
        rep.err(f"{name}: {len(no_sev)} mục `hallucination` thiếu/sai `severity`: {no_sev['item_id'].tolist()[:5]}")
    no_span = hall[hall["hallucinated_span"].isna()]
    if len(no_span):
        rep.warn(f"{name}: {len(no_span)} mục `hallucination` chưa ghi `hallucinated_span`")
    extra_sev = filled[(filled["label"] != "hallucination") & filled["severity"].notna()]
    if len(extra_sev):
        rep.warn(f"{name}: {len(extra_sev)} mục không phải hallucination nhưng có `severity`")
    print("    phân bố nhãn:", filled["label"].value_counts().to_dict())


def cmd_thienkim(a):
    rep = Report()
    print(f"== Kiểm tra meta Thiên kim: {a.meta}")
    if open(a.meta, "rb").read(3) == b"\xef\xbb\xbf":
        rep.warn("File có BOM (UTF-8-sig). Chuẩn nhóm là UTF-8 không BOM.")
    df = pd.read_csv(a.meta, encoding="utf-8-sig", dtype={"id": str, "group": str})
    need = ["id", "group", "direction", "src_text", "mt_text", "label", "branch", "page", "seg"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        rep.err(f"Thiếu cột: {miss}")
        rep.finish()
    rep.ok(f"{len(df)} dòng, {df['group'].nunique()} nhóm (trang), nhánh: {df['branch'].value_counts().to_dict()}")

    if df["id"].duplicated().any():
        rep.err(f"`id` trùng: {df.loc[df['id'].duplicated(), 'id'].head(3).tolist()}")
    m = df["id"].str.extract(ID_RE)
    if m[0].isna().any():
        rep.err(f"{int(m[0].isna().sum())} `id` sai mẫu tk?_pXXX_sXX_(dich|chuoi)_*: {df.loc[m[0].isna(), 'id'].head(3).tolist()}")
    else:
        if not (m[0].astype(int) == df["page"]).all(): rep.err("Số trang trong `id` ≠ cột `page`")
        if not (m[1].astype(int) == df["seg"]).all(): rep.err("Số đoạn trong `id` ≠ cột `seg`")
        if not ((m[2] == "dich") == (df["branch"] == "test_dich")).all(): rep.err("Nhánh trong `id` ≠ cột `branch`")
    if not (df["group"] == df["page"].map(lambda p: f"tk_p{int(p):03d}")).all():
        rep.err("`group` không đúng dạng tk_pXXX theo `page`")
    if df["direction"].nunique() != 1 or df["direction"].iloc[0] != "zho_Hans_vie_Latn":
        rep.warn(f"`direction` khác zho_Hans_vie_Latn: {df['direction'].unique().tolist()}")
    for c in ("src_text", "mt_text"):
        empty = df[c].isna() | (df[c].astype(str).str.strip() == "")
        if empty.any(): rep.err(f"`{c}` rỗng ở {int(empty.sum())} dòng")
    if "pair_ids" in df.columns:
        import re as _re
        ch = df[df["pair_ids"].notna()]
        known = set(df["id"])
        # pair_ids có thể là một danh sách id cách nhau bằng dấu phẩy/chấm phẩy/khoảng trắng
        bad = ch[ch["pair_ids"].map(lambda v: any(t not in known for t in _re.split(r"[;,| ]+", str(v)) if t))]
        if len(bad): rep.warn(f"`pair_ids` trỏ tới id không có trong file: {len(bad)}/{len(ch)} dòng, ví dụ {bad['id'].head(2).tolist()}")
        else: rep.ok("`pair_ids` đều trỏ được")
    lab = pd.to_numeric(df["label"], errors="coerce")
    if (df["label"].notna() & ~lab.isin([0, 1])).any():
        rep.err("`label` chỉ nhận 0, 1 hoặc để trống (không ghi 'unk')")
    ratio = df["mt_text"].str.len() / df["src_text"].str.len()
    print(f"  [thông tin] mt/src độ dài: trung vị {ratio.median():.2f}, p90 {ratio.quantile(.9):.2f}, max {ratio.max():.1f}; "
          f"mt>2000 ký tự: {(df['mt_text'].str.len() > 2000).sum()}; mt còn chữ Hán: {df['mt_text'].str.contains(r'[一-鿿]').mean():.0%}")
    if a.ids:
        exp = {l.strip() for l in open(a.ids, encoding="utf-8") if l.strip()}
        got = set(df["id"])
        if exp != got:
            rep.err(f"Tập `id` ≠ {a.ids}: thiếu {len(exp - got)}, thừa {len(got - exp)}")
        else:
            rep.ok(f"`id` khớp {a.ids}")

    if a.review:
        print(f"\n== Kiểm tra phiếu rà: {a.review}")
        r = pd.read_excel(a.review, sheet_name="review")
        need_r = ["item_id", "page", "source_zh", "mt", "label", "severity", "hallucinated_span"]
        miss = [c for c in need_r if c not in r.columns]
        if miss:
            rep.err(f"Phiếu thiếu cột {miss}"); rep.finish()
        rep.ok(f"{len(r)} mục, {r['page'].nunique()} trang")
        if not r["item_id"].is_unique: rep.err("`item_id` trùng")
        leak = [c for c in r.columns if FORBIDDEN_COL.search(str(c))]
        if leak: rep.err(f"Phiếu có cột có thể lộ tầng mẫu/điểm: {leak}")
        d = df[df["branch"] == "test_dich"][["id", "page", "mt_text", "src_text"]]
        j = r.merge(d, left_on=["page", "mt"], right_on=["page", "mt_text"], how="left")
        if j["id"].isna().any(): rep.err(f"{int(j['id'].isna().sum())} mục không nối được về meta bằng (page, mt)")
        if j["item_id"].duplicated().any() or j["id"].dropna().duplicated().any():
            rep.err("Có mục nối được tới nhiều dòng meta hoặc hai mục cùng một dòng meta")
        if j["id"].notna().all() and not j["id"].duplicated().any(): rep.ok("80/80 mục nối ngược được về `id` meta (chỉ nhánh test_dich)")
        check_review_rows(r, rep, Path(a.review).name)
    rep.finish()


def cmd_agree(a):
    rep = Report()
    A = pd.read_excel(a.a, sheet_name="review").set_index("item_id")
    B = pd.read_excel(a.b, sheet_name="review").set_index("item_id")
    print(f"== Đồng thuận giữa hai người rà: {a.a} vs {a.b}")
    check_review_rows(A.reset_index(), rep, Path(a.a).name)
    check_review_rows(B.reset_index(), rep, Path(a.b).name)
    if set(A.index) != set(B.index): rep.err("Hai phiếu không cùng tập `item_id`")
    ids = sorted(set(A.index) & set(B.index))
    both = [i for i in ids if pd.notna(A.at[i, "label"]) and pd.notna(B.at[i, "label"])]
    la, lb = [A.at[i, "label"] for i in both], [B.at[i, "label"] for i in both]
    print(f"\n  Cả hai đã điền: {len(both)} mục")
    print(f"  Đồng thuận 3 nhãn: {sum(x == y for x, y in zip(la, lb)) / max(len(both), 1):.1%}, Cohen's κ (3 nhãn) = {cohen_kappa(la, lb):.3f}")
    keep = [(x, y) for x, y in zip(la, lb) if x != "unsure" and y != "unsure"]
    if keep:
        print(f"  Bỏ `unsure`: còn {len(keep)} mục, đồng thuận {sum(x == y for x, y in keep) / len(keep):.1%}, κ = {cohen_kappa([x for x, _ in keep], [y for _, y in keep]):.3f}")
    print(f"  `unsure`: người A {sum(x == 'unsure' for x in la)}, người B {sum(y == 'unsure' for y in lb)}")
    diff = [i for i, x, y in zip(both, la, lb) if x != y]
    print(f"  Lệch nhãn: {len(diff)} mục (cần thảo luận): {diff[:15]}")
    rep.finish()


def cmd_halomi(a):
    from data_halomi import load_halomi
    rep = Report()
    df = load_halomi(a.tsv)
    n_dev, n_test = int((df["split"] == "dev").sum()), int((df["split"] == "test").sum())
    print(f"== HalOmi `natural`: {len(df)} dòng; dev {n_dev}; test {n_test}; {df['direction'].nunique()} hướng; "
          f"tỷ lệ Hallucination {df['label'].mean():.1%}")
    (rep.ok if len(df) == 2865 else rep.warn)(f"số dòng natural = {len(df)} (kỳ vọng 2865)")
    (rep.ok if n_dev == 301 else rep.warn)(f"dev = {n_dev} (bài 1: 301)")
    if not 2558 <= n_test <= 2570: rep.warn(f"test = {n_test} (bài 1: 2558; nhóm có thể nhiều hơn ~6 do không biết 6 cặp bị loại)")
    else: rep.ok(f"test = {n_test} (bài 1: 2558, chênh {n_test - 2558})")
    if df["direction"].nunique() != 18: rep.warn("Số hướng dịch ≠ 18")
    if df["id"].duplicated().any(): rep.err("`id` trùng")
    for sp, path in (("dev", a.ids_dev), ("test", a.ids_test)):
        if path:
            exp = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
            got = df.loc[df["split"] == sp, "id"].tolist()
            (rep.ok if set(exp) == set(got) else rep.err)(f"ids {sp}: file {len(exp)} vs build {len(got)} {'khớp' if set(exp) == set(got) else 'KHÔNG khớp'}")
    rep.finish()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("thienkim"); p.add_argument("--meta", required=True); p.add_argument("--review"); p.add_argument("--ids"); p.set_defaults(f=cmd_thienkim)
    p = sub.add_parser("agree"); p.add_argument("--a", required=True); p.add_argument("--b", required=True); p.set_defaults(f=cmd_agree)
    p = sub.add_parser("halomi"); p.add_argument("--tsv", required=True); p.add_argument("--ids-dev"); p.add_argument("--ids-test"); p.set_defaults(f=cmd_halomi)
    a = ap.parse_args(); a.f(a)