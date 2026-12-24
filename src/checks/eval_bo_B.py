"""Chấm bộ B Thiên kim: so điểm mỗi bản hỏng với cặp gốc của nó.

    python src/checks/eval_bo_B.py --ids label/ids_thienkim_B.txt --results results/thienkim_B__*.csv --out results/summary_thienkim_B.csv

- Loại bản hỏng đọc từ đuôi ID: orig (cặp gốc), swap (tráo nguồn), clause (thay một mệnh đề), repeat (chèn lặp).
- cao_hon / hoa / thap_hon: tỷ lệ bản hỏng có điểm cao hơn, bằng, thấp hơn cặp gốc (cao = nghi hơn).
- chenh_TB: chênh lệch điểm trung bình (hỏng - gốc), khoảng 95% bootstrap theo trang. Thang điểm mỗi máy dò khác nhau,
  không so cột này giữa các máy dò.
- bat_duoc / bao_nham: tỷ lệ pred = 1 trên bản hỏng / trên cặp gốc, theo ngưỡng đã khóa trên HalOmi dev.
- Bộ B là dữ liệu nhân tạo: không so số tuyệt đối với HalOmi hay bộ A.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_csv import check_csv  # noqa: E402

KIEU = ("swap", "clause", "repeat")
SEED = 42


def khoang(x, trang, n_boot):
    """Khoảng 95% của trung bình, lấy mẫu lại theo trang."""
    nhom = [x[trang == t] for t in np.unique(trang)]
    tong, dem = np.array([g.sum() for g in nhom]), np.array([len(g) for g in nhom])
    ix = np.random.default_rng(SEED).integers(0, len(nhom), size=(n_boot, len(nhom)))
    return np.percentile(tong[ix].sum(1) / dem[ix].sum(1), [2.5, 97.5])


def cham(df, n_boot=2000):
    d = df.copy()
    d[["cap", "kieu"]] = d["id"].str.rsplit("_", n=1, expand=True)
    la = set(d["kieu"]) - {"orig", *KIEU}
    if la:
        raise ValueError(f"Đuôi ID lạ: {sorted(la)}")
    goc = d[d["kieu"] == "orig"].set_index("cap")
    rows = []
    for k in KIEU:
        h = d[d["kieu"] == k]
        thieu = set(h["cap"]) - set(goc.index)
        if thieu:
            raise ValueError(f"{k}: {len(thieu)} bản hỏng không có cặp gốc, ví dụ {sorted(thieu)[:3]}")
        if h.empty:
            continue
        g = goc.loc[h["cap"]]
        lech = h["score"].to_numpy(float) - g["score"].to_numpy(float)
        hoa = np.abs(lech) < 1e-9
        cao = (lech > 0) & ~hoa
        trang = h["group"].to_numpy()
        lo, hi = khoang(lech, trang, n_boot)
        clo, chi = khoang(cao.astype(float), trang, n_boot)
        co_pred = h["pred"].notna().all() and g["pred"].notna().all()
        rows.append({"detector": df["detector"].iloc[0], "loai": k, "n": len(h),
                     "cao_hon": round(cao.mean(), 3), "cao_hon_95CI": f"[{clo:.2f}, {chi:.2f}]",
                     "hoa": round(hoa.mean(), 3), "thap_hon": round((~cao & ~hoa).mean(), 3),
                     "chenh_TB": round(lech.mean(), 4), "chenh_95CI": f"[{lo:.3f}, {hi:.3f}]",
                     "bat_duoc": round(h["pred"].astype(float).mean(), 3) if co_pred else None,
                     "bao_nham": round(g["pred"].astype(float).mean(), 3) if co_pred else None})
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--ids")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out")
    a = ap.parse_args()
    files = sorted({f for p in a.results for f in (glob.glob(p) or [p])})
    rows = []
    for f in files:
        d = check_csv(f, a.ids)
        if d["dataset"].iloc[0] != "thienkim_B":
            sys.exit(f"{f}: dataset={d['dataset'].iloc[0]}, cần thienkim_B")
        if d["pred"].isna().any():
            print(f"[LƯU Ý] {f}: cột pred trống, chạy lại với --threshold đã khóa trên dev để có bat_duoc / bao_nham")
        rows += cham(d, a.n_boot)
    t = pd.DataFrame(rows).sort_values(["loai", "cao_hon"], ascending=[True, False])
    print(t.to_string(index=False))
    if a.out:
        t.to_csv(a.out, index=False, encoding="utf-8")
        print("Đã ghi", a.out)


if __name__ == "__main__":
    main()
