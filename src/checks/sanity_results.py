"""Kiểm tra độ hợp lý của KẾT QUẢ (không chỉ định dạng file) trước khi đưa vào báo cáo.

    python src/checks/sanity_results.py --results-dir results --ids-dev label/ids_halomi_dev.txt --ids-test label/ids_halomi_test.txt

Với mỗi máy dò có đủ file dev và test của HalOmi, in:
- MCC dev và MCC test (chênh lệch lớn là bình thường vì dev chỉ có hai hướng deu<->eng, nhưng phải giải thích trong bài).
- AUROC dev và test: nếu AUROC test cao mà MCC test thấp thì ngưỡng dev không hợp với test.
- Tỉ lệ dự đoán dương trên test so với tỉ lệ dương thật (chỉ mô tả; việc ngưỡng dev có chuyển sang test được hay không xem MCC chọn ngưỡng trên test).
- MCC test nếu chọn ngưỡng tối ưu trên test: CHỈ để CHẨN ĐOÁN, không đưa vào bảng chính (đó là gian lận ngưỡng).
- AUROC theo từng hướng: nhỏ nhất, lớn nhất, và số hướng có AUROC < 0,55 (gần ngẫu nhiên).
Cuối cùng in các cảnh báo cần giải thích trong báo cáo.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metrics as M  # noqa: E402


def auroc(df):
    y = df["label"].astype(int)
    return float(roc_auc_score(y, df["score"])) if 0 < y.sum() < len(y) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--ids-dev")
    ap.add_argument("--ids-test")
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args()

    files = {}
    for p in Path(a.results_dir).glob("halomi_*__*__*.csv"):
        m = re.match(r"(halomi_dev|halomi_test)__(.+)__(\d{8})\.csv$", p.name)
        if m:
            kind, det, date = m.groups()
            files.setdefault(det, {}).setdefault(kind, []).append((date, p))
    rows, warns = [], []
    for det, d in sorted(files.items()):
        if det in a.exclude or "halomi_dev" not in d or "halomi_test" not in d:
            continue
        dev = M.load_run(str(max(d["halomi_dev"])[1]), a.ids_dev)
        test = M.load_run(str(max(d["halomi_test"])[1]), a.ids_test)
        thr, dev_mcc = M.best_threshold(dev["score"], dev["label"], "mcc")
        r = M.compute_metrics(test["score"], test["label"], thr)
        _, oracle = M.best_threshold(test["score"], test["label"], "mcc")
        pred_rate = float((test["score"] >= thr).mean())
        prev = float(test["label"].mean())
        per = {k: auroc(g) for k, g in test.groupby("direction")}
        per = {k: v for k, v in per.items() if not np.isnan(v)}
        weak = sum(v < 0.55 for v in per.values())
        rows.append({"detector": det, "dev_MCC": round(dev_mcc, 3), "test_MCC": round(r["MCC"], 3),
                     "dev_AUROC": round(auroc(dev), 3), "test_AUROC": round(auroc(test), 3),
                     "pred_pos_rate": round(pred_rate, 3), "true_pos_rate": round(prev, 3),
                     "oracle_test_MCC(chẩn đoán)": round(oracle, 3),
                     "AUROC_huong_min": round(min(per.values()), 3), "AUROC_huong_max": round(max(per.values()), 3),
                     "so_huong_<0.55": f"{weak}/{len(per)}"})
        if auroc(test) < 0.5:
            warns.append(f"{det}: AUROC test < 0,5: điểm có thể bị đảo dấu (điểm cao phải là đáng ngờ).")
        if abs(pred_rate - prev) > 0.15:
            warns.append(f"{det}: tỉ lệ dự đoán dương ({pred_rate:.2f}) khác tỉ lệ dương thật ({prev:.2f}); đây chỉ là mô tả, chưa phải kết luận về ngưỡng (xem cột oracle_test_MCC).")
        if oracle - r["MCC"] > 0.05:
            warns.append(f"{det}: MCC chọn ngưỡng trên test cao hơn {oracle - r['MCC']:.2f} so với ngưỡng dev: ngưỡng dev chưa tối ưu cho test (chỉ để chẩn đoán, đừng đổi ngưỡng).")
        if dev_mcc - r["MCC"] > 0.25:
            warns.append(f"{det}: MCC dev cao hơn test {dev_mcc - r['MCC']:.2f}: giải thích bằng dev chỉ có hai hướng deu<->eng.")
        if weak >= max(3, len(per) // 3):
            warns.append(f"{det}: {weak}/{len(per)} hướng có AUROC < 0,55: nêu nhóm hướng ít tài nguyên trong phần Analysis.")
    if not rows:
        sys.exit("Không có máy dò nào đủ cả file dev và test.")
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    print()
    for w in warns:
        print("[CẦN GIẢI THÍCH]", w)
    if not warns:
        print("Không có cảnh báo bất thường.")


if __name__ == "__main__":
    main()