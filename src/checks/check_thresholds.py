"""Kiểm tra file cấu hình ngưỡng của các máy dò (ví dụ config/detectors_traditional.yaml).

    python src/checks/check_thresholds.py --config config/detectors_traditional.yaml \
        --ids-dev label/ids_halomi_dev.txt --ids-test label/ids_halomi_test.txt

Với mỗi máy dò trong YAML, script kiểm tra:
  1. file dev và test tồn tại, đúng chuẩn CSV, khớp danh sách ID, đúng tên tập (halomi_dev / halomi_test);
  2. ngưỡng trong YAML cho MCC trên dev bằng MCC cao nhất có thể đạt được (tức là đúng là ngưỡng chọn trên dev),
     và `dev_mcc` ghi trong YAML khớp số tính lại;
  3. cột `pred` của file test bằng đúng (score >= ngưỡng YAML) ở MỌI dòng: chứng minh test không bị chỉnh ngưỡng;
  4. `model`, `detector` trong file CSV khớp YAML.
Cuối cùng in bảng MCC test để lead đối chiếu.
Thoát mã 1 nếu có LỖI.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_csv import check_csv  # noqa: E402
from metrics import best_threshold, compute_metrics  # noqa: E402

errors, warnings = [], []


def err(m): errors.append(m); print("  [LỖI]", m)
def warn(m): warnings.append(m); print("  [CẢNH BÁO]", m)
def ok(m): print("  [ok]", m)


def load_yaml(path):
    try:
        import yaml
    except ImportError:
        sys.exit("Thiếu PyYAML. Cài: pip install pyyaml (và thêm `pyyaml` vào requirements.txt).")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def mcc_at(df, thr):
    return compute_metrics(df["score"].astype(float), df["label"].astype(int), thr)["MCC"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ids-dev")
    ap.add_argument("--ids-test")
    ap.add_argument("--tol", type=float, default=1e-6, help="Sai số cho phép khi so MCC")
    ap.add_argument("--root", default=".", help="Thư mục gốc repo để ghép đường dẫn file trong YAML")
    a = ap.parse_args()

    conf = load_yaml(a.config)
    objective = conf.get("objective", "mcc")
    if objective != "mcc":
        warn(f"objective={objective}: script này so theo MCC; kết quả chỉ để tham khảo")
    rows = []
    for name, c in conf["detectors"].items():
        print(f"\n== {name}")
        thr = float(c["threshold"])
        try:
            dev_path, test_path = Path(a.root) / c["dev_csv"], Path(a.root) / c["test_csv"]
        except KeyError as e:
            err(f"{name}: thiếu khóa {e} trong YAML"); continue
        missing = [str(p) for p in (dev_path, test_path) if not p.is_file()]
        if missing:
            err(f"{name}: không thấy file {missing}. Đã commit chưa?"); continue
        try:
            dev = check_csv(str(dev_path), a.ids_dev)
            test = check_csv(str(test_path), a.ids_test)
        except ValueError as e:
            err(f"{name}: {e}"); continue
        ok(f"dev {len(dev)} dòng, test {len(test)} dòng đúng chuẩn CSV")
        for tag, d, want in (("dev", dev, "halomi_dev"), ("test", test, "halomi_test")):
            if d["dataset"].iloc[0] != want:
                err(f"{name}: file {tag} có dataset={d['dataset'].iloc[0]!r}, cần {want!r}")
            if d["detector"].iloc[0] != name:
                err(f"{name}: file {tag} có detector={d['detector'].iloc[0]!r}, khác khóa YAML {name!r}")
            if "model" in d.columns and c.get("model") and set(d["model"].dropna()) != {c["model"]}:
                err(f"{name}: file {tag} có model={sorted(set(d['model'].dropna()))}, YAML ghi {c['model']!r}")
        # 2. ngưỡng là ngưỡng tốt nhất trên dev
        dd = dev.dropna(subset=["label"])
        t_best, mcc_best = best_threshold(dd["score"], dd["label"].astype(int), objective)
        mcc_yaml = mcc_at(dd, thr)
        if abs(mcc_yaml - mcc_best) <= a.tol:
            ok(f"ngưỡng YAML {thr:.10g} cho MCC dev {mcc_yaml:.6f} = MCC cao nhất ({mcc_best:.6f})"
               + ("" if abs(thr - t_best) < 1e-9 else f"; ngưỡng thấp nhất đạt MCC đó là {t_best:.10g} (đồng hạng)"))
        else:
            err(f"ngưỡng YAML {thr:.10g} cho MCC dev {mcc_yaml:.6f} < MCC cao nhất {mcc_best:.6f} (ngưỡng {t_best:.10g})")
        if "dev_mcc" in c and abs(float(c["dev_mcc"]) - mcc_yaml) > max(a.tol, 5e-7):
            err(f"dev_mcc trong YAML {c['dev_mcc']} ≠ số tính lại {mcc_yaml:.6f}")
        # pred của dev
        if dev["pred"].notna().all() and not (dev["pred"].astype(int).to_numpy() == (dev["score"].to_numpy() >= thr)).all():
            err("cột pred của file dev không bằng (score >= ngưỡng YAML)")
        # 3. pred của test = score >= ngưỡng YAML
        if test["pred"].isna().all():
            warn("cột pred của test trống: Lead sẽ tính từ ngưỡng, nhưng nên điền để có bằng chứng")
        else:
            exp = (test["score"].to_numpy(float) >= thr).astype(int)
            got = test["pred"].astype(int).to_numpy()
            bad = np.flatnonzero(exp != got)
            if len(bad) == 0:
                ok("pred của test = (score >= ngưỡng YAML) ở mọi dòng")
            else:
                near = np.abs(test["score"].to_numpy(float)[bad] - thr) < 1e-9
                msg = f"{len(bad)} dòng test có pred khác (score >= ngưỡng YAML), ví dụ id {test['id'].iloc[bad[0]]}"
                if near.all():
                    warn(msg + ": tất cả sát ngưỡng (< 1e-9), có thể do làm tròn ngưỡng khi ghi YAML")
                else:
                    err(msg + ": ngưỡng dùng cho test khác ngưỡng khóa trên dev")
        tt = test.dropna(subset=["label"])
        r = compute_metrics(tt["score"].astype(float), tt["label"].astype(int), thr)
        rows.append({"detector": name, "thr": round(thr, 6), "dev_MCC": round(mcc_yaml, 4),
                     "test_MCC": round(r["MCC"], 4), "test_F1": round(r["F1"], 4),
                     "PR_AUC": round(r["PR_AUC"], 4), "AUROC": round(r["AUROC"], 4)})
    if rows:
        print("\n" + pd.DataFrame(rows).to_string(index=False))
    print(f"\nTổng: {len(errors)} lỗi, {len(warnings)} cảnh báo.")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
