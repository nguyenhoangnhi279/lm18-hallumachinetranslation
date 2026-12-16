"""Hàm dùng chung cho các máy dò (độ dài, lặp, embedding): chạy, đo thời gian, chọn ngưỡng và kiểm tra CSV."""
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from check_csv import check_csv  # noqa: E402
from data_halomi import load_halomi, load_meta_csv  # noqa: E402
from metrics import best_threshold, compute_metrics, per_direction  # noqa: E402

OUT_COLUMNS = ["id", "dataset", "direction", "group", "detector", "score", "pred", "label", "time_ms", "model"]


def load_input_df(tsv_path=None, meta_path=None, dataset=None, split=None, ids_path=None):
    """Đọc dữ liệu đầu vào từ `halomi_full.tsv` hoặc từ file `meta_<dataset>.csv`."""
    if meta_path:
        if not dataset:
            raise ValueError("Dùng --meta thì phải truyền --dataset (ví dụ thienkim_A) để tên file và cột `dataset` đúng.")
        return load_meta_csv(meta_path, dataset=dataset, ids_path=ids_path)
    dataset = dataset or "halomi_dev"
    if split is None and dataset in {"halomi_dev", "halomi_test"}:
        split = dataset.split("_", 1)[1]
    return load_halomi(tsv_path, split=split, ids_path=ids_path)


def build_result_df(df, detector_name, scores, times_ms, model_name, dataset=None, threshold=None, objective="mcc"):
    """Đóng gói điểm và thời gian chạy theo batch thành DataFrame."""
    if len(scores) != len(df) or len(times_ms) != len(df):
        raise ValueError(f"Số phần tử không khớp: df={len(df)}, scores={len(scores)}, times_ms={len(times_ms)}")
    clean_scores = []
    for s in scores:
        val = float(s)
        if not math.isfinite(val):
            raise ValueError(f"Điểm không hữu hạn từ {detector_name}: {s!r}")
        clean_scores.append(val)

    ds_name = dataset if dataset is not None else str(df["dataset"].iloc[0])

    if "label" in df.columns:
        raw_labels = pd.to_numeric(df["label"], errors="coerce")
        has_valid_labels = bool(raw_labels.notna().any())
        labels_series = raw_labels.astype("Int64")
    else:
        has_valid_labels = False
        labels_series = pd.Series([pd.NA] * len(df), dtype="Int64")

    used_thr = threshold
    # Chỉ được chọn ngưỡng trên tập dev. Tập test/Thiên kim phải truyền --threshold (hoặc để trống `pred`).
    if used_thr is None and ds_name.endswith("_dev") and has_valid_labels and not raw_labels.isna().any():
        used_thr, _ = best_threshold(clean_scores, raw_labels.astype(int), objective=objective)
    elif used_thr is None:
        print(f"Lưu ý: không chọn ngưỡng trên `{ds_name}` (chỉ chọn trên *_dev); cột `pred` để trống. Truyền --threshold lấy từ dev để điền `pred`.")

    if used_thr is not None:
        pred_series = pd.Series([1 if s >= used_thr else 0 for s in clean_scores], dtype="Int64")
    else:
        pred_series = pd.Series([pd.NA] * len(df), dtype="Int64")

    out = pd.DataFrame({
        "id": df["id"].astype(str).tolist(),
        "dataset": [ds_name] * len(df),
        "direction": df["direction"].astype(str).tolist(),
        "group": df["group"].astype(str).tolist(),
        "detector": [detector_name] * len(df),
        "score": clean_scores,
        "pred": pred_series,
        "label": labels_series,
        "time_ms": [round(float(t), 4) for t in times_ms],
        "model": [model_name] * len(df),
    })[OUT_COLUMNS]

    return out, used_thr


def run_detector(df, detector_name, score_fn, model_name, dataset=None, threshold=None, objective="mcc"):
    """Chạy `score_fn(src_text, mt_text)` trên từng dòng, tính `time_ms`, chọn/áp ngưỡng và trả về DataFrame chuẩn."""
    scores = []
    times_ms = []
    for src_text, mt_text in zip(df["src_text"], df["mt_text"]):
        t0 = time.perf_counter()
        s = float(score_fn(src_text, mt_text))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        scores.append(s)
        times_ms.append(round(dt_ms, 4))

    return build_result_df(
        df=df,
        detector_name=detector_name,
        scores=scores,
        times_ms=times_ms,
        model_name=model_name,
        dataset=dataset,
        threshold=threshold,
        objective=objective,
    )


def save_and_verify(result_df, out_dir, dataset, detector_name, date_str=None, ids_path=None):
    """Lưu file CSV theo tên chuẩn `<dataset>__<detector>__<yyyymmdd>.csv` và kiểm tra qua `check_csv`."""
    day = date_str or datetime.now().strftime("%Y%m%d")
    out_path = Path(out_dir) / f"{dataset}__{detector_name}__{day}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(out_path, index=False, encoding="utf-8")
    check_csv(str(out_path), ids_path=ids_path)
    return out_path


def print_summary(result_df, used_thr, out_path):
    """In tóm tắt ngưỡng và các độ đo (nếu có nhãn) trên kết quả vừa chạy."""
    print(f"Đã lưu & kiểm tra chuẩn OK: {out_path} ({len(result_df)} dòng)")
    print(f"Thời gian trung bình: {result_df['time_ms'].mean():.4f} ms/cặp")
    if used_thr is not None:
        print(f"Ngưỡng sử dụng: {used_thr:.6f}")

    valid = result_df.dropna(subset=["label"]).copy()
    if len(valid) and used_thr is not None:
        y = valid["label"].astype(int).to_numpy()
        s = valid["score"].astype(float).to_numpy()
        res = compute_metrics(s, y, used_thr)
        print("Tổng hợp:", {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()})
        print(per_direction(valid.assign(label=valid["label"].astype(int)), used_thr).round(4).to_string())
