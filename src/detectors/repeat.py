"""Máy dò hallucination dạng lặp bằng top n-gram (`repeat`).

Theo 2 paper Raunak et al. (2021) và Tang et al. (2025, mục 6.4):
đếm tần suất xuất hiện lớn nhất của n-gram liên tiếp trong bản dịch trừ đi
tần suất lớn nhất trong câu nguồn: `max(0, top_ngram_mt - top_ngram_src)`.
Điểm càng cao càng nghi có lặp bất thường (hallucination dạng dao động).

Bộ tách token xử lý được cả ngôn ngữ có khoảng trắng lẫn chữ Hán (mỗi ký tự Hán là 1 token)
để dùng thống nhất trên HalOmi (gồm EN<->ZH) và Thiên kim (ZH->VI).

Ví dụ chạy trên HalOmi dev:
    python src/detectors/repeat.py --tsv ../lm18_data/halomi/data/halomi_full.tsv --ids label/ids_halomi_dev.txt
Code commit này được review bởi human.
"""
import argparse
import re
from collections import Counter

from _common import load_input_df, print_summary, run_detector, save_and_verify

_TOKEN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]|[\w]+|[^\w\s]", re.UNICODE)


def tokenize(text):
    """Tách token hỗ trợ cả chữ có dấu cách lẫn từng ký tự CJK và dấu câu lặp."""
    return _TOKEN_RE.findall(str(text).lower())


def top_ngram_count(tokens, n=4):
    """Số lần xuất hiện lớn nhất của một n-gram liên tiếp trong danh sách token."""
    if len(tokens) < n or n <= 0:
        return 0
    counts = Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    return max(counts.values()) if counts else 0


def score_repeat(src_text, mt_text, n=4):
    """Độ chênh lặp top n-gram giữa bản dịch và câu nguồn (càng cao = càng nghi bịa)."""
    mt_top = top_ngram_count(tokenize(mt_text), n=n)
    src_top = top_ngram_count(tokenize(src_text), n=n)
    return float(max(0, mt_top - src_top))


def main():
    ap = argparse.ArgumentParser(description="Chạy máy dò đếm lặp top n-gram (repeat).")
    ap.add_argument("--tsv", default=None, help="Đường dẫn tới halomi_full.tsv")
    ap.add_argument("--meta", default=None, help="Hoặc đường dẫn tới meta_<dataset>.csv")
    ap.add_argument("--dataset", default=None, help="halomi_dev | halomi_test | thienkim_A | ... (bắt buộc khi dùng --meta)")
    ap.add_argument("--split", choices=["dev", "test"], default=None)
    ap.add_argument("--ids", default=None, help="File ids chuẩn để đối chiếu/khớp thứ tự")
    ap.add_argument("--n", type=int, default=4, help="Kích thước n-gram (mặc định 4)")
    ap.add_argument("--threshold", type=float, default=None, help="Ngưỡng cố định (bỏ trống để chọn trên dev)")
    ap.add_argument("--objective", choices=["mcc", "f1"], default="mcc")
    ap.add_argument("--date", default=None, help="Ngày yyyymmdd đặt tên file (mặc định hôm nay)")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args()

    df = load_input_df(a.tsv, a.meta, dataset=a.dataset, split=a.split, ids_path=a.ids)
    res_df, used_thr = run_detector(
        df=df,
        detector_name="repeat",
        score_fn=lambda s, m: score_repeat(s, m, n=a.n),
        model_name=f"top-ngram-{a.n}",
        dataset=a.dataset,
        threshold=a.threshold,
        objective=a.objective,
    )
    out_path = save_and_verify(res_df, a.out_dir, str(res_df["dataset"].iloc[0]), "repeat", date_str=a.date, ids_path=a.ids)
    print_summary(res_df, used_thr, out_path)


if __name__ == "__main__":
    main()