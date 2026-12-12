"""Kiểm tra ĐƯỜNG ỐNG ĐÁNH GIÁ (cho lead).

    python src/checks/check_pipeline.py selftest
    python src/checks/check_pipeline.py baseline --tsv data/halomi_full.tsv --out-dir results --date 20261212
    python src/checks/check_pipeline.py evaluate --dev results/halomi_dev__length__X.csv --test results/halomi_test__length__Y.csv

`baseline`: lấy các cột điểm CÓ SẴN của HalOmi (LaBSE, SONAR, BLASER-2 QE, ...) xuất ra CSV đúng chuẩn nhóm,
chọn ngưỡng trên dev, đo test. Dùng để kiểm tra toàn bộ đường ống ngay cả khi các máy dò của nhóm chưa xong,
và để đối chiếu với bài 1 (Hình 2).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metrics as M  # noqa: E402
from check_csv import check_csv  # noqa: E402
from data_halomi import load_halomi  # noqa: E402

HALOMI_SCORES = ["score_labse", "score_sonar_cosine", "score_blaser2_qe", "score_laser", "score_comet_qe", "score_xnli", "score_log_loss"]
OUT_COLUMNS = ["id", "dataset", "direction", "group", "detector", "score", "pred", "label", "time_ms", "model"]


def cmd_selftest(_):
    M.selftest()


def cmd_baseline(a):
    df_all = load_halomi(a.tsv)
    day = a.date or pd.Timestamp.today().strftime("%Y%m%d")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for col in [c for c in HALOMI_SCORES if c in df_all.columns]:
        name = "halomi_" + col.replace("score_", "")
        files = {}
        dev = df_all[df_all["split"] == "dev"]
        thr, devv = M.best_threshold(dev[col], dev["label"], a.objective)
        for sp in ("dev", "test"):
            d = df_all[df_all["split"] == sp]
            o = pd.DataFrame({"id": d["id"], "dataset": f"halomi_{sp}", "direction": d["direction"], "group": d["group"],
                              "detector": name, "score": d[col].astype(float),
                              "pred": (d[col] >= thr).astype(int), "label": d["label"], "time_ms": "", "model": "precomputed-halomi"})[OUT_COLUMNS]
            p = out / f"halomi_{sp}__{name}__{day}.csv"
            o.to_csv(p, index=False, encoding="utf-8")
            check_csv(str(p))
            files[sp] = o
        t = files["test"]
        r = M.compute_metrics(t["score"], t["label"], thr)
        lo, hi = M.bootstrap_ci(t.assign(label=t["label"].astype(int)), thr, "MCC", a.n_boot)
        rows.append({"detector": name, "thr_dev": round(thr, 4), "dev_" + a.objective: round(devv, 3), "test_MCC": round(r["MCC"], 3),
                     "MCC_CI": f"[{lo:.3f}, {hi:.3f}]", "test_F1": round(r["F1"], 3), "macro_F1": round(r["macro_F1"], 3),
                     "PR_AUC": round(r["PR_AUC"], 3), "AUROC": round(r["AUROC"], 3)})
        if r["AUROC"] < 0.5: print(f"  [CẢNH BÁO] {col}: AUROC < 0.5, kiểm tra dấu điểm")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nĐã ghi các file CSV chuẩn vào {out}/ (đều qua check_csv). Đối chiếu MCC trung bình với Hình 2 của bài 1.")


def cmd_evaluate(a):
    dev, test = M.load_run(a.dev), M.load_run(a.test)
    if dev["dataset"].iloc[0] != "halomi_dev" or test["dataset"].iloc[0] != "halomi_test":
        print("[CẢNH BÁO] --dev phải là file halomi_dev, --test phải là file halomi_test")
    thr, v = M.best_threshold(dev["score"], dev["label"], a.objective)
    print(f"Ngưỡng chọn trên dev theo {a.objective.upper()}: {thr:.6g} ({a.objective.upper()} dev = {v:.3f})")
    print("Test:", {k: round(x, 4) if isinstance(x, float) else x for k, x in M.compute_metrics(test["score"], test["label"], thr).items()})
    lo, hi = M.bootstrap_ci(test, thr, "MCC", a.n_boot)
    print(f"MCC 95% CI: [{lo:.3f}, {hi:.3f}]")
    print(M.per_direction(test, thr).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest").set_defaults(f=cmd_selftest)
    p = sub.add_parser("baseline"); p.add_argument("--tsv", required=True); p.add_argument("--out-dir", default="results")
    p.add_argument("--date"); p.add_argument("--objective", choices=["mcc", "f1"], default="mcc"); p.add_argument("--n-boot", type=int, default=300); p.set_defaults(f=cmd_baseline)
    p = sub.add_parser("evaluate"); p.add_argument("--dev", required=True); p.add_argument("--test", required=True)
    p.add_argument("--objective", choices=["mcc", "f1"], default="mcc"); p.add_argument("--n-boot", type=int, default=1000); p.set_defaults(f=cmd_evaluate)
    a = ap.parse_args(); a.f(a)
