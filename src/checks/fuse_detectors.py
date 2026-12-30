"""Kết hợp hai máy dò (không học tham số): chuẩn hóa điểm theo trung bình và độ lệch chuẩn TRÊN DEV, lấy trung bình,
chọn ngưỡng trên dev (MCC), áp lên các tập còn lại. Sinh CSV đúng chuẩn nhóm cho máy dò `fusion_<A>_<B>`.

    python src/checks/fuse_detectors.py --results-dir results --a labse --b llm_qwen7b_4bit --date 20261229

Công thức chốt TRƯỚC khi chạy test (kết hợp là thí nghiệm exploratory; ghi rõ trong báo cáo):
    fused = ( z_A + z_B ) / 2,  z_X = (score_X - mean_dev(X)) / std_dev(X)
Chạy một lần. Không đổi công thức sau khi thấy điểm test.
Ra: results/<dataset>__fusion_<A>_<B>__<date>.csv cho halomi_dev, halomi_test, thienkim_A, thienkim_B (tập nào có).
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metrics as M  # noqa: E402

DATASETS = ["halomi_dev", "halomi_test", "thienkim_A", "thienkim_B"]


def latest(results_dir, dataset, det):
    fs = sorted(glob.glob(os.path.join(results_dir, f"{dataset}__{det}__*.csv")))
    if len(fs) > 1:
        print(f"  [lưu ý] {dataset}/{det}: có {len(fs)} file, dùng file mới nhất theo tên: {os.path.basename(fs[-1])}")
    return fs[-1] if fs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--date", required=True, help="yyyymmdd, ngày ghi trong tên file đầu ra")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    out_dir = a.out_dir or a.results_dir
    name = f"fusion_{a.a}_{a.b}"

    dev_a = latest(a.results_dir, "halomi_dev", a.a)
    dev_b = latest(a.results_dir, "halomi_dev", a.b)
    if not dev_a or not dev_b:
        sys.exit("Thiếu file halomi_dev của một trong hai máy dò.")
    da, db = pd.read_csv(dev_a), pd.read_csv(dev_b)
    dev = da.merge(db[["id", "score", "time_ms"]], on="id", suffixes=("_a", "_b"))
    if len(dev) != len(da) or len(dev) != len(db):
        sys.exit("ID dev của hai máy dò không trùng nhau.")
    stats = {"a": (dev["score_a"].mean(), dev["score_a"].std(ddof=0)),
             "b": (dev["score_b"].mean(), dev["score_b"].std(ddof=0))}
    print(f"Thống kê chuẩn hóa (từ dev): {a.a} mean={stats['a'][0]:.4f} std={stats['a'][1]:.4f}; "
          f"{a.b} mean={stats['b'][0]:.4f} std={stats['b'][1]:.4f}")

    def fuse(df):
        return ((df["score_a"] - stats["a"][0]) / stats["a"][1] + (df["score_b"] - stats["b"][0]) / stats["b"][1]) / 2

    dev["fused"] = fuse(dev)
    thr, mcc = M.best_threshold(dev["fused"].values, dev["label"].astype(int).values, "mcc")
    print(f"Ngưỡng chọn trên dev: {thr:.6f}, MCC dev = {mcc:.4f}")

    for ds in DATASETS:
        fa, fb = latest(a.results_dir, ds, a.a), latest(a.results_dir, ds, a.b)
        if not fa or not fb:
            print(f"  [bỏ qua] {ds}: thiếu file")
            continue
        xa, xb = pd.read_csv(fa), pd.read_csv(fb)
        d = xa.merge(xb[["id", "score", "time_ms"]], on="id", suffixes=("_a", "_b"))
        if len(d) != len(xa) or len(d) != len(xb):
            sys.exit(f"{ds}: ID của hai máy dò không trùng nhau.")
        fused = fuse(d)
        out = pd.DataFrame({
            "id": d["id"], "dataset": d["dataset"], "direction": d["direction"], "group": d["group"],
            "detector": name, "score": fused, "pred": (fused >= thr).astype(int), "label": d["label"],
            "time_ms": d["time_ms_a"] + d["time_ms_b"], "model": f"fusion({a.a}+{a.b})"})
        path = os.path.join(out_dir, f"{ds}__{name}__{a.date}.csv")
        out.to_csv(path, index=False)
        lab = out["label"].notna() & (out["label"].astype(str) != "")
        extra = ""
        if lab.any() and out.loc[lab, "label"].astype(float).nunique() == 2:
            m = M.compute_metrics(out.loc[lab, "score"].values, out.loc[lab, "label"].astype(float).astype(int).values, thr)
            extra = f"  MCC={m['MCC']:.3f} AUROC={m['AUROC']:.3f}"
        print(f"  ghi {path} ({len(out)} dòng){extra}")


if __name__ == "__main__":
    main()