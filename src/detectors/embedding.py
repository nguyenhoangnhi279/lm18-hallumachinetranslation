"""Máy dò hallucination bằng embedding đa ngôn ngữ (`labse`, mặc định `sentence-transformers/LaBSE`).

Mã hóa cặp (câu nguồn, bản dịch) thành vector chuẩn hóa L2 theo batch trên GPU/CPU,
tính độ tương đồng cosine và đảo dấu theo quy ước của nhóm:
    score = 1.0 - cosine_similarity(emb(src), emb(mt))
Điểm càng cao thì khả năng là bịa.

Ví dụ chạy trên HalOmi dev:
    python src/detectors/embedding.py --tsv ../lm18_data/halomi/data/halomi_full.tsv --dataset halomi_dev --ids label/ids_halomi_dev.txt
"""
import argparse
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from _common import build_result_df, load_input_df, print_summary, save_and_verify
from metrics import best_threshold


def _set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync_if_cuda(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def score_batches(model, src_texts, mt_texts, batch_size=32, device="cpu"):
    """Tính `1 - cosine` theo batch và đo thời gian suy luận trung bình mỗi cặp (ms)."""
    if not src_texts:
        return [], []

    # Khởi động trước 1 cặp để việc khởi tạo CUDA/cache không làm lệch `time_ms`.
    _sync_if_cuda(device)
    model.encode([src_texts[0], mt_texts[0]], batch_size=2, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    _sync_if_cuda(device)

    scores = []
    times_ms = []
    for i in range(0, len(src_texts), batch_size):
        b_src = src_texts[i:i + batch_size]
        b_mt = mt_texts[i:i + batch_size]

        _sync_if_cuda(device)
        t0 = time.perf_counter()
        emb_src = model.encode(b_src, batch_size=len(b_src), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        emb_mt = model.encode(b_mt, batch_size=len(b_mt), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        _sync_if_cuda(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        cos = np.clip(np.sum(emb_src * emb_mt, axis=1), -1.0, 1.0)
        batch_scores = (1.0 - cos).tolist()
        per_pair_ms = round(dt_ms / len(b_src), 4)

        scores.extend(batch_scores)
        times_ms.extend([per_pair_ms] * len(b_src))

    return scores, times_ms


def main():
    ap = argparse.ArgumentParser(description="Chạy máy dò embedding đa ngôn ngữ (mặc định LaBSE).")
    ap.add_argument("--tsv", default=None, help="Đường dẫn tới halomi_full.tsv")
    ap.add_argument("--meta", default=None, help="Hoặc đường dẫn tới meta_<dataset>.csv")
    ap.add_argument("--dataset", default=None, help="halomi_dev | halomi_test | thienkim_A | ... (bắt buộc khi dùng --meta)")
    ap.add_argument("--split", choices=["dev", "test"], default=None)
    ap.add_argument("--ids", default=None, help="File ids chuẩn để đối chiếu/khớp thứ tự")
    ap.add_argument("--model", default="sentence-transformers/LaBSE", help="Tên checkpoint HuggingFace/SentenceTransformer")
    ap.add_argument("--detector", default="labse", help="Tên detector ghi vào cột/tên file (mặc định labse)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default=None, help="cuda hoặc cpu (mặc định tự chọn cuda nếu có)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold", type=float, default=None, help="Ngưỡng cố định (bắt buộc trên test/Thiên kim nếu muốn điền pred)")
    ap.add_argument("--objective", choices=["mcc", "f1"], default="mcc")
    ap.add_argument("--date", default=None, help="Ngày yyyymmdd đặt tên file (mặc định hôm nay)")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args()

    _set_seed(a.seed)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang tải mô hình {a.model} trên thiết bị `{device}`...")
    st_model = SentenceTransformer(a.model, device=device)

    df = load_input_df(a.tsv, a.meta, dataset=a.dataset, split=a.split, ids_path=a.ids)
    src_texts = [str(x) for x in df["src_text"]]
    mt_texts = [str(x) for x in df["mt_text"]]
    scores, times_ms = score_batches(st_model, src_texts, mt_texts, batch_size=a.batch_size, device=device)

    res_df, used_thr = build_result_df(
        df=df,
        detector_name=a.detector,
        scores=scores,
        times_ms=times_ms,
        model_name=a.model,
        dataset=a.dataset,
        threshold=a.threshold,
        objective=a.objective,
    )
    ds_name = str(res_df["dataset"].iloc[0])
    out_path = save_and_verify(res_df, a.out_dir, ds_name, a.detector, date_str=a.date, ids_path=a.ids)
    print_summary(res_df, used_thr, out_path)

    if ds_name.endswith("_dev") and "label" in res_df.columns and not res_df["label"].isna().any():
        thr_f1, f1_dev = best_threshold(res_df["score"], res_df["label"].astype(int), objective="f1")
        print(f"[Tham khảo bài 1 §2.4] Ngưỡng tối ưu F1 trên dev = {thr_f1:.6f} (F1 dev = {f1_dev:.4f})")


if __name__ == "__main__":
    main()
