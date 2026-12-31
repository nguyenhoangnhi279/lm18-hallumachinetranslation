"""Đánh giá các máy dò trên bộ B (hallucination tổng hợp, nhãn biết trước).

    python src/checks/eval_setB.py --variants setB_variants.csv --results results/thienkim_B__*.csv \
        [--exclude-orig tkB_p034_s05_dich_orig]

Cấu trúc bộ B: mỗi đoạn gốc (orig, nhãn 0) có 3 biến thể bị làm hỏng (clause = thay một mệnh đề của bản Việt bằng
mệnh đề ở trang khác, repeat = lặp thêm một cụm từ của bản Việt, swap = giữ bản Việt, thay nguồn bằng đoạn khác), nhãn 1. Với mỗi máy dò, mỗi kiểu lỗi in:
- AUROC: biến thể so với bản gốc (n gốc đối n biến thể), khoảng tin cậy 95% bootstrap theo ĐOẠN GỐC;
- win_rate: tỉ lệ đoạn gốc mà biến thể có điểm CAO HƠN bản gốc của chính nó (ghép cặp, hoà tính 0,5). Không cần ngưỡng.
Cuối cùng một dòng 'tất cả' (150 biến thể đối 50 gốc).

Lưu ý khi viết báo cáo: lỗi tổng hợp dễ hơn lỗi tự nhiên, và `repeat`/`length` gần như được thiết kế để bắt `repeat`/`clause`,
nên kết quả của chúng ở bộ B có tính vòng tròn. Chỉ dùng bộ B để so máy dò nào bắt kiểu lỗi nào.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_csv import check_csv  # noqa: E402


def auc(pos, neg):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg]))


def win(pos, neg):
    d = np.asarray(pos) - np.asarray(neg)
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def boot(wide, cols, fn, n=1000, seed=42):
    """wide: mỗi dòng một đoạn gốc; cols = (cột biến thể hoặc danh sách, cột orig)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        s = wide.iloc[rng.integers(0, len(wide), len(wide))]
        out.append(fn(s))
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", required=True, help="setB_variants.csv (id, orig_id, variant, ...)")
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--exclude-orig", nargs="*", default=[],
                    help="id gốc bị loại (cả 3 biến thể), ví dụ gốc đã được gán là hallucination ở bộ A")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()

    v = pd.read_csv(a.variants, dtype=str)
    need = {"id", "orig_id", "variant"}
    if not need <= set(v.columns):
        sys.exit(f"setB_variants thiếu cột {sorted(need - set(v.columns))}")
    if a.exclude_orig:
        gone = v["orig_id"].isin(a.exclude_orig)
        print(f"Loại {gone.sum()} dòng (gốc: {a.exclude_orig})")
        v = v[~gone]
    kinds = [k for k in ("clause", "repeat", "swap") if k in set(v["variant"])]
    rows = []
    for path in a.results:
        r = check_csv(path)
        if r["dataset"].iloc[0] != "thienkim_B":
            print(f"[bỏ qua] {path}: dataset={r['dataset'].iloc[0]}, cần thienkim_B")
            continue
        det = r["detector"].iloc[0]
        d = v.merge(r[["id", "score"]], on="id", how="left")
        if d["score"].isna().any():
            sys.exit(f"{path}: thiếu điểm cho {int(d['score'].isna().sum())} id của bộ B")
        wide = d.pivot(index="orig_id", columns="variant", values="score").dropna()
        for k in kinds:
            f_auc = lambda w, k=k: auc(w[k].to_numpy(), w["orig"].to_numpy())
            f_win = lambda w, k=k: win(w[k].to_numpy(), w["orig"].to_numpy())
            lo, hi = boot(wide, k, f_auc, a.n_boot)
            wl, wh = boot(wide, k, f_win, a.n_boot)
            rows.append({"detector": det, "kiểu lỗi": k, "n_gốc": len(wide),
                         "AUROC": round(f_auc(wide), 3), "AUROC_CI95": f"[{lo:.2f}, {hi:.2f}]",
                         "win_rate": round(f_win(wide), 3), "win_CI95": f"[{wl:.2f}, {wh:.2f}]"})
        f_all = lambda w: auc(np.r_[tuple(w[k].to_numpy() for k in kinds)], w["orig"].to_numpy())
        f_wall = lambda w: float(np.mean([win(w[k].to_numpy(), w["orig"].to_numpy()) for k in kinds]))
        lo, hi = boot(wide, None, f_all, a.n_boot)
        wl, wh = boot(wide, None, f_wall, a.n_boot)
        rows.append({"detector": det, "kiểu lỗi": "tất cả", "n_gốc": len(wide), "AUROC": round(f_all(wide), 3),
                     "AUROC_CI95": f"[{lo:.2f}, {hi:.2f}]", "win_rate": round(f_wall(wide), 3),
                     "win_CI95": f"[{wl:.2f}, {wh:.2f}]"})
    if not rows:
        sys.exit("Không có file nào dùng được.")
    print("\n" + pd.DataFrame(rows).to_string(index=False))
    print("\n[LƯU Ý] Lỗi tổng hợp dễ hơn lỗi tự nhiên; repeat/length gần như được thiết kế để bắt repeat/clause (vòng tròn). "
          "Chỉ dùng để so máy dò nào bắt kiểu lỗi nào, không dùng để kết luận máy dò 'tốt' nói chung.")


if __name__ == "__main__":
    main()