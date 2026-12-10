"""Đánh giá máy dò hallucination (vai Đánh giá và viết).

Đọc file CSV điểm theo chuẩn của nhóm (xem CSV_STANDARD.md), chọn ngưỡng trên dev,
đo trên test đúng một lần, tính khoảng tin cậy bootstrap theo nhóm nguồn (`group`),
và so hai máy dò bằng bootstrap ghép cặp.

Dùng nhanh:
    python src/metrics.py --dev results/halomi_dev__labse__20261211.csv \
                          --test results/halomi_test__labse__20261218.csv
So hai máy dò trên test:
    python src/metrics.py --compare results/halomi_test__labse__X.csv results/halomi_test__llm_qwen3b__Y.csv \
                          --thr-a 0.31 --thr-b 0.07
"""
# ============================================================================
#  1) CHỌN NGƯỠNG  -> hàm best_threshold(). Dùng cho máy dò cho ra ĐIỂM SỐ
#     (độ dài, lặp, embedding, điểm LLM). Thử mọi ngưỡng trên tập DEV, giữ ngưỡng
#     tốt nhất theo MỘT tiêu chí:
#         objective="mcc"  (MẶC ĐỊNH của nhóm): ngưỡng cho MCC cao nhất
#         objective="f1"   : ngưỡng cho F1 (lớp Hallucination) cao nhất.
#                            Bài 1 chọn ngưỡng cho baseline embedding theo cách này,
#                            nên dùng "f1" nếu muốn số baseline embedding so được với bài 1.
#     Ngưỡng chọn xong thì CỐ ĐỊNH, đem áp vào test, đo đúng một lần.
#
#  2) CHỌN PROMPT  -> hàm pick_prompt(). Dùng cho LLM. Mỗi prompt chạy trên dev,
#     tính MCC riêng từng hướng dịch (DE->EN, EN->DE), lấy TRUNG BÌNH hai MCC đó;
#     prompt nào trung bình cao nhất thì chọn (đúng cách bài 1 chọn prompt).
#
# Ví dụ tự kiểm tra bằng tay (chạy: python src/metrics.py --selftest):
#     điểm [0.2, 0.4, 0.5, 0.6, 0.8, 0.9], nhãn thật [0, 0, 1, 0, 1, 1]
#     -> ngưỡng 0.5 cho MCC = 0.707, F1 = 0.857 (cả hai tiêu chí cùng chọn 0.5).
# ============================================================================
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score,
                             matthews_corrcoef, roc_auc_score)

from check_csv import check_csv

SEED = 42


# ---------- đọc dữ liệu ----------
def load_run(path, ids_path=None):
    """Đọc và kiểm tra một file CSV điểm; bỏ dòng chưa có nhãn."""
    df = check_csv(path, ids_path)
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


# ---------- ngưỡng ----------
def best_threshold(score, label, objective="mcc"):
    """Chọn ngưỡng trên DEV. Trả về (ngưỡng, giá trị tiêu chí tại ngưỡng đó).

    - Cách làm: thử mỗi điểm số xuất hiện trong dữ liệu làm ngưỡng; với mỗi ngưỡng
      dự đoán 1 (Hallucination) khi score >= ngưỡng, tính tiêu chí, giữ ngưỡng tốt nhất.
      Nếu hai ngưỡng hòa nhau thì lấy ngưỡng thấp hơn.
    - objective="mcc": tiêu chí là MCC (mặc định cho mọi máy dò của nhóm).
    - objective="f1": tiêu chí là F1 của lớp Hallucination (cách bài 1 chọn ngưỡng cho embedding).
    - KHÔNG gọi hàm này trên tập test."""
    score, label = np.asarray(score, float), np.asarray(label, int)
    cands = np.unique(score)
    best_t, best_m = cands[0], -2.0
    for t in cands:
        pred = (score >= t).astype(int)
        m = matthews_corrcoef(label, pred) if objective == "mcc" else f1_score(label, pred, zero_division=0)
        if m > best_m:
            best_t, best_m = t, m
    return float(best_t), float(best_m)


# ---------- độ đo ----------
def compute_metrics(score, label, thr):
    score, label = np.asarray(score, float), np.asarray(label, int)
    pred = (score >= thr).astype(int)
    both = len(np.unique(label)) == 2
    return {
        "n": int(len(label)),
        "n_pos": int(label.sum()),
        "MCC": float(matthews_corrcoef(label, pred)),
        "F1": float(f1_score(label, pred, zero_division=0)),
        "macro_F1": float(f1_score(label, pred, average="macro", zero_division=0)),
        "PR_AUC": float(average_precision_score(label, score)) if both else float("nan"),
        "AUROC": float(roc_auc_score(label, score)) if both else float("nan"),
    }


# ---------- bootstrap theo nhóm nguồn ----------
def _group_index(df):
    return [np.asarray(ix) for ix in df.groupby("group", sort=True).indices.values()]


def _resample(groups, rng):
    pick = rng.integers(0, len(groups), size=len(groups))
    return np.concatenate([groups[i] for i in pick])


def bootstrap_ci(df, thr, metric="MCC", n_boot=1000, seed=SEED):
    """Khoảng tin cậy 95% của một độ đo, lấy mẫu lại theo `group` (không theo từng dòng)."""
    rng = np.random.default_rng(seed)
    groups = _group_index(df)
    s, y = df["score"].to_numpy(), df["label"].to_numpy()
    vals = []
    for _ in range(n_boot):
        ix = _resample(groups, rng)
        v = compute_metrics(s[ix], y[ix], thr)[metric]
        if not np.isnan(v):
            vals.append(v)
    return tuple(np.percentile(vals, [2.5, 97.5]))


def paired_bootstrap_diff(df_a, df_b, thr_a, thr_b, metric="MCC", n_boot=1000, seed=SEED):
    """Chênh lệch (A - B) của một độ đo trên cùng ID, khoảng tin cậy 95%.
    Hai máy dò phải chạy trên cùng danh sách ID. Nếu khoảng không chứa 0 thì khác biệt đáng tin."""
    m = df_a.merge(df_b[["id", "score"]], on="id", suffixes=("_a", "_b"))
    if len(m) != len(df_a) or len(m) != len(df_b):
        raise ValueError(f"Hai file không cùng tập ID (khớp {len(m)}/{len(df_a)}/{len(df_b)}).")
    rng = np.random.default_rng(seed)
    groups = _group_index(m)
    sa, sb, y = m["score_a"].to_numpy(), m["score_b"].to_numpy(), m["label"].to_numpy()
    diffs = []
    for _ in range(n_boot):
        ix = _resample(groups, rng)
        va = compute_metrics(sa[ix], y[ix], thr_a)[metric]
        vb = compute_metrics(sb[ix], y[ix], thr_b)[metric]
        if not (np.isnan(va) or np.isnan(vb)):
            diffs.append(va - vb)
    point = compute_metrics(sa, y, thr_a)[metric] - compute_metrics(sb, y, thr_b)[metric]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def mean_mcc_over_directions(df, thr):
    """MCC riêng từng hướng dịch rồi lấy trung bình (dùng chọn prompt, như bài 1)."""
    vals = [compute_metrics(g["score"], g["label"], thr)["MCC"] for _, g in df.groupby("direction")]
    return float(np.mean(vals))


def pick_prompt(dev_runs):
    """Chọn prompt tốt nhất cho LLM trên DEV.

    dev_runs: dict {tên_prompt: DataFrame điểm dev đã qua load_run} (cùng tập ID, dev có 2 hướng DE<->EN).
    Với mỗi prompt: chọn ngưỡng trên toàn dev (theo MCC), rồi tính MCC từng hướng và lấy TRUNG BÌNH.
    Trả về bảng xếp hạng (cao nhất ở trên); prompt đầu bảng là prompt được chọn."""
    rows = []
    for name, df in dev_runs.items():
        thr, _ = best_threshold(df["score"], df["label"])
        rows.append({"prompt": name, "threshold": thr, "mean_MCC": mean_mcc_over_directions(df, thr)})
    return pd.DataFrame(rows).sort_values("mean_MCC", ascending=False).reset_index(drop=True)


def selftest():
    """Ví dụ 6 cặp để tự kiểm tra bằng tay (xem đầu file)."""
    s, y = [0.2, 0.4, 0.5, 0.6, 0.8, 0.9], [0, 0, 1, 0, 1, 1]
    thr, mcc = best_threshold(s, y, "mcc")
    thr_f, f1 = best_threshold(s, y, "f1")
    r = compute_metrics(s, y, 0.5)
    assert thr == 0.5 and abs(mcc - 0.7071) < 1e-3, (thr, mcc)
    assert thr_f == 0.5 and abs(f1 - 0.8571) < 1e-3, (thr_f, f1)
    assert abs(r["MCC"] - 0.7071) < 1e-3 and abs(r["F1"] - 0.8571) < 1e-3
    print(f"OK. Ngưỡng chọn theo MCC = {thr}, MCC = {mcc:.3f}; theo F1 = {thr_f}, F1 = {f1:.3f}")


def per_direction(df, thr):
    rows = []
    for d, g in df.groupby("direction"):
        r = compute_metrics(g["score"], g["label"], thr)
        r["direction"] = d
        rows.append(r)
    return pd.DataFrame(rows).set_index("direction")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="chạy ví dụ 6 cặp để kiểm tra bằng tay")
    ap.add_argument("--objective", choices=["mcc", "f1"], default="mcc",
                    help="tiêu chí chọn ngưỡng trên dev: mcc (mặc định) hoặc f1 (cách bài 1 làm cho embedding)")
    ap.add_argument("--dev")
    ap.add_argument("--test")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--thr-a", type=float)
    ap.add_argument("--thr-b", type=float)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()

    if a.selftest:
        selftest()
    if a.dev and a.test:
        dev, test = load_run(a.dev), load_run(a.test)
        thr, dev_val = best_threshold(dev["score"], dev["label"], a.objective)
        print(f"Ngưỡng chọn trên dev theo {a.objective.upper()}: {thr:.4f} ({a.objective.upper()} dev = {dev_val:.3f})  <- ghi vào configs/")
        res = compute_metrics(test["score"], test["label"], thr)
        lo, hi = bootstrap_ci(test, thr, "MCC", a.n_boot)
        print("Test:", {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()})
        print(f"MCC 95% CI: [{lo:.3f}, {hi:.3f}]")
        print(per_direction(test, thr).round(3).to_string())
    if a.compare:
        A, B = load_run(a.compare[0]), load_run(a.compare[1])
        p, lo, hi = paired_bootstrap_diff(A, B, a.thr_a, a.thr_b, "MCC", a.n_boot)
        print(f"MCC(A) - MCC(B) = {p:.3f}, 95% CI [{lo:.3f}, {hi:.3f}]")
