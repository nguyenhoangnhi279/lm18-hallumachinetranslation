"""Bảng kết quả HalOmi test cho TẤT CẢ máy dò trong thư mục results/ (việc của lead).

    python src/checks/make_halomi_table.py --results-dir results --ids-dev label/ids_halomi_dev.txt --ids-test label/ids_halomi_test.txt
    python src/checks/make_halomi_table.py --results-dir results --compare llm_qwen7b_4bit labse
    python src/checks/make_halomi_table.py --results-dir results --exclude halomi_laser halomi_xnli

Với mỗi máy dò có cả file `halomi_dev__<tên>__<ngày>.csv` và `halomi_test__<tên>__<ngày>.csv` (lấy file mới nhất):
chọn ngưỡng trên DEV (MCC hoặc F1), đo TEST đúng một lần, kèm khoảng tin cậy 95% (bootstrap theo `group`),
MCC trung bình theo hướng dịch, F1, macro-F1, PR-AUC, AUROC và thời gian trung vị mỗi cặp.
Ghi kết quả ra results/summary_halomi_test.csv và in bảng Markdown để dán vào báo cáo.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metrics as M  # noqa: E402

NAME_RE = re.compile(r"^(halomi_dev|halomi_test)__(.+)__(\d{8})\.csv$")


def discover(results_dir, exclude):
    found = {}
    for p in sorted(Path(results_dir).glob("halomi_*__*__*.csv")):
        m = NAME_RE.match(p.name)
        if not m:
            continue
        split, det, day = m.groups()
        if det in exclude:
            continue
        found.setdefault(det, {}).setdefault(split, []).append((day, p))
    pairs = {}
    for det, d in found.items():
        if "halomi_dev" in d and "halomi_test" in d:
            pairs[det] = (max(d["halomi_dev"])[1], max(d["halomi_test"])[1])
        else:
            print(f"[bỏ qua] {det}: thiếu file {'dev' if 'halomi_dev' not in d else 'test'}")
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--ids-dev")
    ap.add_argument("--ids-test")
    ap.add_argument("--objective", choices=["mcc", "f1"], default="mcc")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="So hai máy dò bằng bootstrap ghép cặp (MCC A - MCC B)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    pairs = discover(a.results_dir, set(a.exclude))
    if not pairs:
        sys.exit("Không tìm thấy cặp file dev/test nào trong " + a.results_dir)
    rows, runs = [], {}
    for det, (pd_dev, pd_test) in pairs.items():
        print(f"{det:24s} dev={pd_dev.name}  test={pd_test.name}")
        dev, test = M.load_run(str(pd_dev), a.ids_dev), M.load_run(str(pd_test), a.ids_test)
        thr, dev_val = M.best_threshold(dev["score"], dev["label"], a.objective)
        r = M.compute_metrics(test["score"], test["label"], thr)
        lo, hi = M.bootstrap_ci(test, thr, "MCC", a.n_boot)
        full = pd.read_csv(pd_test)
        # cột pred trong file được tạo bằng ngưỡng MCC; chỉ đối chiếu khi bảng cũng dùng MCC
        if a.objective == "mcc" and full["pred"].notna().all():
            bad = int(((full["score"] >= thr).astype(int) != full["pred"].astype(int)).sum())
            if bad:
                print(f"  [CẢNH BÁO] {det}: {bad} dòng pred của file test khác (score >= ngưỡng chọn trên dev). Chạy check_thresholds.py.")
        tm = full["time_ms"].median() if "time_ms" in full and full["time_ms"].notna().any() else np.nan
        rows.append({"detector": det, "n_test": len(test), f"thr_dev({a.objective})": round(thr, 4),
                     "dev_MCC": round(M.compute_metrics(dev["score"], dev["label"], thr)["MCC"], 3),
                     "test_MCC": round(r["MCC"], 3), "MCC_95CI": f"[{lo:.3f}, {hi:.3f}]",
                     "MCC_mean_dir": round(M.mean_mcc_over_directions(test, thr), 3),
                     "F1": round(r["F1"], 3), "macro_F1": round(r["macro_F1"], 3),
                     "PR_AUC": round(r["PR_AUC"], 3), "AUROC": round(r["AUROC"], 3),
                     "ms_per_pair": None if np.isnan(tm) else round(float(tm), 3)})
        runs[det] = (test, thr)
    table = pd.DataFrame(rows).sort_values("test_MCC", ascending=False).reset_index(drop=True)
    out = Path(a.out or Path(a.results_dir) / "summary_halomi_test.csv")
    table.to_csv(out, index=False)
    try:
        text = table.to_markdown(index=False)
    except ImportError:  # thiếu `tabulate`
        text = table.to_string(index=False)
    print("\n" + text)
    print(f"\nĐã ghi {out}. Tỷ lệ Hallucination trên test: {test['label'].mean():.1%} ({int(test['label'].sum())}/{len(test)}).")
    if a.compare:
        A_, B_ = a.compare
        if A_ not in runs or B_ not in runs:
            sys.exit(f"Không có máy dò {A_!r} hoặc {B_!r}. Có: {sorted(runs)}")
        (ta, tha), (tb, thb) = runs[A_], runs[B_]
        d, lo, hi = M.paired_bootstrap_diff(ta, tb, tha, thb, "MCC", max(a.n_boot, 1000))
        verdict = "khác biệt đáng tin (khoảng không chứa 0)" if lo > 0 or hi < 0 else "CHƯA kết luận được ai hơn (khoảng chứa 0)"
        print(f"\nMCC({A_}) - MCC({B_}) = {d:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}] -> {verdict}")


if __name__ == "__main__":
    main()