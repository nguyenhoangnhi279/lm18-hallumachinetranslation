"""Đánh giá các máy dò trên Thiên kim bộ A bằng nhãn đã chốt (việc của lead, chạy sau khi có nhãn).

    python src/checks/eval_thienkim.py --meta meta_thienkim_A.csv --key sample_key.csv \
        --results results/thienkim_A__length__*.csv results/thienkim_A__repeat__*.csv results/thienkim_A__labse__*.csv
    python src/checks/eval_thienkim.py ... --show-top 10      # in 10 dòng điểm cao nhất của mỗi máy dò, phục vụ phân tích lỗi

- Nhãn lấy từ cột `label` (0/1; trống = chưa rà hoặc `unsure`) của bảng meta, KHÔNG lấy từ file điểm của máy dò,
  nên không phải chạy lại máy dò khi nhãn thay đổi.
- `sample_key.csv` (do bạn Dữ liệu giữ) nối `item_id` với `id` meta và cho biết tầng mẫu S1/S2/S3. Tên cột mặc định:
  item_id, id, tier. Đổi bằng --key-id-col, --key-tier-col nếu file thật khác.
- Chỉ dùng độ đo không cần ngưỡng (AUROC, PR-AUC, precision@k) vì chưa có dev Thiên kim có nhãn.
- S2 là mẫu ngẫu nhiên nên là tầng DUY NHẤT dùng để ước lượng hiệu quả. S1 được chọn bằng cờ lặp/dài nên tuần hoàn với
  máy dò `length` và `repeat`; S3 do một LLM ngoài nhóm chọn.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_csv import check_csv  # noqa: E402


def prec_at_k(score, label, k):
    if len(score) < k:
        return np.nan
    top = np.argsort(-np.asarray(score), kind="stable")[:k]
    return float(np.asarray(label)[top].mean())


def metrics_subset(d):
    y, s = d["label"].astype(int).to_numpy(), d["score"].astype(float).to_numpy()
    out = {"n": len(d), "n_pos": int(y.sum()), "prevalence": round(float(y.mean()), 3) if len(y) else np.nan}
    if 0 < y.sum() < len(y):
        out["AUROC"] = round(float(roc_auc_score(y, s)), 3)
        out["PR_AUC"] = round(float(average_precision_score(y, s)), 3)
        rng = np.random.default_rng(42)
        bs = []
        for _ in range(1000):
            i = rng.integers(0, len(y), len(y))
            if 0 < y[i].sum() < len(i):
                bs.append(roc_auc_score(y[i], s[i]))
        out["AUROC_CI95"] = f"[{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]" if bs else ""
    else:
        out["AUROC"] = out["PR_AUC"] = np.nan
        out["AUROC_CI95"] = ""
    for k in (5, 10):
        v = prec_at_k(s, y, k)
        out[f"P@{k}"] = None if np.isnan(v) else round(v, 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--key")
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--key-id-col", default="id")
    ap.add_argument("--key-tier-col", default="tier")
    ap.add_argument("--show-top", type=int, default=0)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="Loại khỏi đánh giá: id meta hoặc item_id trong sample_key (ví dụ A014) - mục chưa chốt nhãn")
    ap.add_argument("--severity", help="CSV có cột id,severity (setA_labels.csv); bật thêm dòng '(bỏ small)'")
    ap.add_argument("--key-item-col", default="item_id")
    a = ap.parse_args()

    meta = pd.read_csv(a.meta, encoding="utf-8-sig", dtype={"id": str})
    lab = pd.to_numeric(meta["label"], errors="coerce")
    if (meta["label"].notna() & ~lab.isin([0, 1])).any():
        sys.exit("Cột `label` của meta chỉ nhận 0, 1 hoặc trống.")
    meta = meta.assign(label=lab)[["id", "label"]]
    key_df = None
    if a.key:
        key_df = pd.read_csv(a.key, encoding="utf-8-sig", dtype=str)
    excl = set(a.exclude)
    if key_df is not None and a.key_item_col in key_df.columns and a.key_id_col in key_df.columns:
        excl |= set(key_df.loc[key_df[a.key_item_col].isin(a.exclude), a.key_id_col])
    if excl:
        hit = meta["id"].isin(excl)
        print(f"Loại {int(hit.sum())} mục khỏi đánh giá (chưa chốt): {sorted(excl & set(meta['id']))}")
        meta.loc[hit, "label"] = np.nan
    sev = None
    if a.severity:
        sev = pd.read_csv(a.severity, dtype=str)[["id", "severity"]]
    print(f"Meta: {len(meta)} dòng, có nhãn {int(meta['label'].notna().sum())}, "
          f"Hallucination {int((meta['label'] == 1).sum())}, Bình thường {int((meta['label'] == 0).sum())}")
    tiers = None
    if a.key:
        key = key_df
        miss = [c for c in (a.key_id_col, a.key_tier_col) if c not in key.columns]
        if miss:
            sys.exit(f"sample_key thiếu cột {miss}. Cột hiện có: {list(key.columns)}. Dùng --key-id-col / --key-tier-col.")
        tiers = key[[a.key_id_col, a.key_tier_col]].rename(columns={a.key_id_col: "id", a.key_tier_col: "tier"})
        print("Tầng mẫu:", tiers["tier"].value_counts().to_dict())

    allrows = []
    for path in a.results:
        r = check_csv(path)
        if r["dataset"].iloc[0] != "thienkim_A":
            print(f"[bỏ qua] {path}: dataset={r['dataset'].iloc[0]}, cần thienkim_A")
            continue
        det = r["detector"].iloc[0]
        d = r[["id", "score"]].merge(meta, on="id", how="left", validate="one_to_one")
        if tiers is not None:
            d = d.merge(tiers, on="id", how="left")
        labeled = d.dropna(subset=["label"])
        if sev is not None:
            labeled = labeled.merge(sev, on="id", how="left")
        subsets = {"tất cả có nhãn": labeled}
        if tiers is not None:
            for t, g in labeled.groupby("tier"):
                subsets[f"{t}" + (" (ngẫu nhiên)" if t == "S2" else "")] = g
        if sev is not None:
            for name, g in list(subsets.items()):
                keep = ~((g["label"] == 1) & (g["severity"] == "small"))
                subsets[name + " (bỏ small)"] = g[keep]
        for name, g in subsets.items():
            allrows.append({"detector": det, "tập": name, **metrics_subset(g)})
        if a.show_top:
            cols = ["id", "score", "label"] + (["tier"] if tiers is not None else [])
            print(f"\n[{det}] {a.show_top} dòng điểm cao nhất (trong cả bảng, kể cả chưa có nhãn):")
            print(d.sort_values("score", ascending=False).head(a.show_top)[cols].to_string(index=False))
    if not allrows:
        sys.exit("Không có file nào dùng được.")
    t = pd.DataFrame(allrows)
    print("\n" + t.to_string(index=False))
    one = t[t["AUROC"].isna()]
    if len(one):
        print("[LƯU Ý] Không tính được AUROC (chỉ có một lớp) ở:", sorted(set(one["tập"])))
    few = t[(t["n_pos"] < 10)]
    if len(few):
        print(f"\n[LƯU Ý] {few[['tập']].drop_duplicates().shape[0]} tập có dưới 10 ca Hallucination: chỉ dùng để mô tả, không kết luận bằng con số.")
    print("[LƯU Ý] S1 tuần hoàn với `length` và `repeat`: không dùng S1 để khen hai máy dò này.")


if __name__ == "__main__":
    main()