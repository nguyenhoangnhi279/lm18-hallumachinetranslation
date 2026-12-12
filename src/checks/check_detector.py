"""Kiểm tra KẾT QUẢ MÁY DÒ (cho bạn Máy dò, bạn LLM và lead).

    python src/checks/check_detector.py --results results/halomi_dev__length__20261212.csv --ids label/ids_halomi_dev.txt
    python src/checks/check_detector.py --results results/halomi_test__length__20261212.csv --ids label/ids_halomi_test.txt \
                                        --dev-results results/halomi_dev__length__20261212.csv

Kiểm tra: đúng chuẩn CSV + đúng tập ID, điểm không suy biến, dấu điểm (cao = nghi hơn),
`pred` ứng với MỘT ngưỡng, và ngưỡng đó đúng là ngưỡng chọn trên DEV (chứng minh không chỉnh trên test).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_csv import check_csv  # noqa: E402
from metrics import best_threshold  # noqa: E402

errors, warnings = [], []


def err(m): errors.append(m); print("  [LỖI]", m)
def warn(m): warnings.append(m); print("  [CẢNH BÁO]", m)
def ok(m): print("  [ok]", m)


def implied_threshold(df):
    """Từ cột pred suy ra khoảng ngưỡng (lo, hi]. Trả None nếu pred không ứng với một ngưỡng duy nhất."""
    d = df.dropna(subset=["pred"])
    if d.empty:
        return None
    s, p = d["score"].to_numpy(float), d["pred"].astype(int).to_numpy()
    lo = s[p == 0].max() if (p == 0).any() else -np.inf
    hi = s[p == 1].min() if (p == 1).any() else np.inf
    return (lo, hi) if lo < hi else "inconsistent"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--ids")
    ap.add_argument("--dev-results", help="File kết quả DEV của cùng máy dò (để kiểm tra ngưỡng của test)")
    ap.add_argument("--objective", choices=["mcc", "f1"], default="mcc")
    a = ap.parse_args()

    print(f"== Kiểm tra máy dò: {a.results}")
    try:
        df = check_csv(a.results, a.ids)
        ok(f"đúng chuẩn CSV{' và khớp danh sách ID' if a.ids else ''} ({len(df)} dòng)")
    except ValueError as e:
        err(str(e)); sys.exit(1)

    ds, det = df["dataset"].iloc[0], df["detector"].iloc[0]
    print(f"  dataset={ds}, detector={det}, model={df['model'].dropna().unique().tolist() if 'model' in df else 'không có cột'}")

    s = df["score"].astype(float)
    if s.nunique() == 1: err("Mọi `score` bằng nhau: máy dò không phân biệt được gì")
    tie = 1 - s.nunique() / len(s)
    ok(f"score: min {s.min():.3g}, trung vị {s.median():.3g}, max {s.max():.3g}, {s.nunique()} giá trị khác nhau")
    if tie > 0.9: warn(f"{tie:.0%} điểm trùng nhau (ví dụ rất nhiều điểm 0): ngưỡng sẽ thô, PR-AUC/AUROC kém ổn định")

    if "model" not in df.columns or df["model"].isna().all(): warn("Cột `model` trống: ghi tên checkpoint/cấu hình")
    if "time_ms" in df.columns and df["time_ms"].notna().any():
        ok(f"time_ms: trung vị {df['time_ms'].median():.4f} ms/cặp, tổng {df['time_ms'].sum() / 1000:.1f} s")
    else:
        warn("Không có `time_ms`: không so được tốc độ (đóng góp 'nhanh hơn')")

    lab = df.dropna(subset=["label"])
    if len(lab) and lab["label"].nunique() == 2:
        y = lab["label"].astype(int).to_numpy()
        auc = roc_auc_score(y, lab["score"].astype(float))
        m1, m0 = lab.loc[y == 1, "score"].mean(), lab.loc[y == 0, "score"].mean()
        print(f"  [thông tin] AUROC = {auc:.3f}; điểm TB nhóm Hallucination {m1:.3g} vs nhóm Bình thường {m0:.3g}")
        if auc < 0.45: err("AUROC < 0.5: có thể điểm bị ĐẢO DẤU (phải cao = nghi hơn; cosine thì ghi 1 - cosine)")
        elif auc < 0.55: warn("AUROC ≈ 0.5: máy dò gần như đoán bừa")
        else: ok("dấu điểm hợp lý (nhóm Hallucination có điểm cao hơn)")
    else:
        print("  [thông tin] không có nhãn đủ hai lớp: bỏ qua kiểm tra dấu điểm")

    imp = implied_threshold(df)
    if imp is None:
        print("  [thông tin] cột `pred` trống: Lead sẽ tính từ ngưỡng của dev")
    elif imp == "inconsistent":
        err("`pred` không ứng với MỘT ngưỡng (có dòng điểm cao hơn mà pred=0): pred bị sửa tay hoặc chọn theo nhãn từng hướng")
    else:
        lo, hi = imp
        ok(f"`pred` ứng với một ngưỡng thuộc khoảng ({lo:.6g}, {hi:.6g}]")
        if ds.endswith("_dev"):
            t, _ = best_threshold(lab["score"], lab["label"].astype(int), a.objective)
            (ok if lo < t <= hi else err)(f"ngưỡng tốt nhất trên dev theo {a.objective.upper()} = {t:.6g} {'nằm trong' if lo < t <= hi else 'KHÔNG nằm trong'} khoảng của pred")
        elif a.dev_results:
            dd = check_csv(a.dev_results).dropna(subset=["label"])
            t, _ = best_threshold(dd["score"], dd["label"].astype(int), a.objective)
            if lo < t <= hi: ok(f"ngưỡng test khớp ngưỡng chọn trên dev ({t:.6g}, {a.objective.upper()}): không chỉnh trên test")
            else: err(f"ngưỡng ở `pred` ({lo:.6g}, {hi:.6g}] KHÁC ngưỡng chọn trên dev {t:.6g}: có dấu hiệu ngưỡng chọn trên test")
        else:
            warn("Tập không phải dev nhưng có `pred`: truyền --dev-results để chứng minh ngưỡng lấy từ dev")

    print(f"\nTổng: {len(errors)} lỗi, {len(warnings)} cảnh báo.")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
