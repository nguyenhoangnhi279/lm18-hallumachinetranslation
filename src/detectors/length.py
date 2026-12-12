"""Máy dò hallucination theo tỷ lệ độ dài đích/nguồn (`length`).

Bản dịch hallucination (đặc biệt dạng lặp) thường dài hơn nhiều so với câu nguồn
(Tang et al., 2025 ghi nhận tỷ lệ độ dài trung bình ~5.7 ở nhóm bịa so với ~1.0 ở nhóm bình thường).
Điểm = len(mt) / max(len(src), 1) (càng cao = càng nghi bịa).

Ví dụ chạy trên HalOmi dev:
    python src/detectors/length.py --tsv ../lm18_data/halomi/data/halomi_full.tsv --ids label/ids_halomi_dev.txt
"""
import argparse

from _common import load_input_df, print_summary, run_detector, save_and_verify


def _normalize_ws(text):
    return " ".join(str(text).split())


def score_length(src_text, mt_text, unit="char"):
    """Tính tỷ lệ độ dài đích/nguồn (hỗ trợ `char` mặc định cho mọi chữ viết kể cả chữ Hán)."""
    src = _normalize_ws(src_text)
    mt = _normalize_ws(mt_text)
    if unit == "char":
        return float(len(mt) / max(len(src), 1))
    if unit == "word":
        return float(len(mt.split()) / max(len(src.split()), 1))
    raise ValueError(f"`unit` chỉ nhận 'char' hoặc 'word', đang là {unit!r}.")


def main():
    ap = argparse.ArgumentParser(description="Chạy máy dò tỷ lệ độ dài (length).")
    ap.add_argument("--tsv", default=None, help="Đường dẫn tới halomi_full.tsv")
    ap.add_argument("--meta", default=None, help="Hoặc đường dẫn tới meta_<dataset>.csv")
    ap.add_argument("--dataset", default=None, help="halomi_dev | halomi_test | thienkim_A | ... (bắt buộc khi dùng --meta)")
    ap.add_argument("--split", choices=["dev", "test"], default=None)
    ap.add_argument("--ids", default=None, help="File ids chuẩn để đối chiếu/khớp thứ tự")
    ap.add_argument("--unit", choices=["char", "word"], default="char")
    ap.add_argument("--threshold", type=float, default=None, help="Ngưỡng cố định (bỏ trống để chọn trên dev)")
    ap.add_argument("--objective", choices=["mcc", "f1"], default="mcc")
    ap.add_argument("--date", default=None, help="Ngày yyyymmdd đặt tên file (mặc định hôm nay)")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args()

    df = load_input_df(a.tsv, a.meta, dataset=a.dataset, split=a.split, ids_path=a.ids)
    res_df, used_thr = run_detector(
        df=df,
        detector_name="length",
        score_fn=lambda s, m: score_length(s, m, unit=a.unit),
        model_name=f"length-ratio-{a.unit}",
        dataset=a.dataset,
        threshold=a.threshold,
        objective=a.objective,
    )
    out_path = save_and_verify(res_df, a.out_dir, str(res_df["dataset"].iloc[0]), "length", date_str=a.date, ids_path=a.ids)
    print_summary(res_df, used_thr, out_path)


if __name__ == "__main__":
    main()