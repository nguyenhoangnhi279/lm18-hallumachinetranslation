"""Smoke test kiểm tra khả năng cài đặt và chạy SONAR / BLASER-QE trên môi trường hiện tại.
Chạy:
    python src/detectors/smoke_sonar_blaser.py
    python src/detectors/smoke_sonar_blaser.py --strict   # trả mã lỗi != 0 nếu thiếu thư viện
"""
import argparse
import importlib
import platform
import sys
import time


SAMPLE_PAIRS = [
    (
        "deu_Latn",
        "eng_Latn",
        "Das Wetter in Berlin ist heute sonnig und mild.",
        "The weather in Berlin is sunny and mild today.",
    ),
    (
        "zho_Hans",
        "vie_Latn",
        "径一寸、下径六分。",
        "Đường kính trên một tấc, đường kính dưới sáu phân.",
    ),
]


def main():
    ap = argparse.ArgumentParser(description="Smoke test SONAR và BLASER 2.0-QE trên 1-2 cặp câu.")
    ap.add_argument("--strict", action="store_true", help="Trả mã lỗi 1 nếu thiếu fairseq2 hoặc sonar.")
    a = ap.parse_args()

    print(f"Platform : {platform.platform()}")
    print(f"Python   : {sys.version.split()[0]}")
    try:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
        print(f"PyTorch  : {torch.__version__} (CUDA available={torch.cuda.is_available()}, device={gpu})")
    except ImportError as exc:
        print(f"PyTorch  : CHƯA CÀI ({exc})")

    missing = []
    for mod in ("fairseq2", "sonar"):
        try:
            m = importlib.import_module(mod)
            print(f"Module {mod}: OK (version={getattr(m, '__version__', 'unknown')})")
        except ImportError as exc:
            print(f"Module {mod}: CHƯA CÓ ({exc})")
            missing.append(mod)

    if missing:
        print("\n[KẾT LUẬN SMOKE TEST]")
        print(f"- Thiếu module: {', '.join(missing)}.")
        if platform.system() == "Windows":
            print("- Lưu ý: `fairseq2` / `sonar-space` thường không có wheel cài sẵn cho Windows.")
        print("- Để test trên Kaggle/Colab Linux GPU, chạy:")
        print("    pip install -q sonar-space")
        print("    python src/detectors/smoke_sonar_blaser.py")
        sys.exit(1 if a.strict else 0)

    import torch
    from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
    from sonar.models.blaser.loader import load_blaser_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nĐang tải SONAR & BLASER 2.0-QE trên {device}...")
    t0 = time.perf_counter()
    t2vec = TextToEmbeddingModelPipeline(
        encoder="text_sonar_basic_encoder",
        tokenizer="text_sonar_basic_encoder",
        device=device,
    )
    blaser = load_blaser_model("blaser_2_0_qe").to(device).eval()
    print(f"Thời gian tải mô hình: {time.perf_counter() - t0:.2f}s")

    for src_lang, tgt_lang, src_text, mt_text in SAMPLE_PAIRS:
        t1 = time.perf_counter()
        emb_src = t2vec.predict([src_text], source_lang=src_lang)
        emb_mt = t2vec.predict([mt_text], source_lang=tgt_lang)
        cos = float(torch.nn.functional.cosine_similarity(emb_src, emb_mt).item())
        with torch.inference_mode():
            blaser_val = float(blaser(src=emb_src, mt=emb_mt).item())
        dt_ms = (time.perf_counter() - t1) * 1000.0
        print(
            f"[{src_lang}->{tgt_lang}] 1-cos={1.0 - cos:.4f}, -blaser2_qe={-blaser_val:.4f}, "
            f"raw_blaser={blaser_val:.4f}, time={dt_ms:.1f} ms"
        )


if __name__ == "__main__":
    main()
