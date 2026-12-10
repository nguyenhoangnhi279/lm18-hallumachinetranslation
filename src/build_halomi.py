"""Tạo ID, group, nhãn và chia dev/test cho HalOmi.

Chạy một lần (trên Kaggle hoặc máy), kết quả cố định cho cả nhóm:
    python src/build_halomi.py --tsv /kaggle/input/lm18-data/halomi_full.tsv --out labels

Tạo:
    labels/meta_halomi_dev.csv, labels/meta_halomi_test.csv   (bảng meta, xem CSV_STANDARD.md mục 7)
    labels/ids_halomi_dev.txt,  labels/ids_halomi_test.txt    (danh sách ID chuẩn)
"""
import argparse
import hashlib
import os

import pandas as pd

DEV_DIRECTIONS = {"deu_Latn_eng_Latn", "eng_Latn_deu_Latn"}  # DE<->EN, theo bài 1
NO_HALLUCINATION = "1_No_hallucination"                         # mọi mức khác (2_, 3_, 4_) = Hallucination


def build(tsv):
    df = pd.read_csv(tsv, sep="\t")
    df["id"] = ["halomi_" + str(i).zfill(5) for i in df.index]   # số dòng gốc, khớp row_id của HalOmi
    df["group"] = ["src_" + hashlib.md5(s.encode("utf-8")).hexdigest()[:8] for s in df["src_text"]]
    df["label"] = (df["class_hall"] != NO_HALLUCINATION).astype(int)
    df = df[df["perturbation"] == "natural"].copy()               # chỉ bản dịch tự nhiên
    df["split"] = df["direction"].map(lambda d: "dev" if d in DEV_DIRECTIONS else "test")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--out", default="labels")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = build(a.tsv)
    cols = ["id", "group", "direction", "src_text", "mt_text", "label",
            "class_hall", "perturbation", "src_lang", "tgt_lang"]
    for split in ["dev", "test"]:
        part = df[df["split"] == split]
        part[cols].to_csv(f"{a.out}/meta_halomi_{split}.csv", index=False)
        with open(f"{a.out}/ids_halomi_{split}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(part["id"]) + "\n")
        print(f"{split}: {len(part)} cặp, {int(part['label'].sum())} Hallucination "
              f"({part['label'].mean():.1%}), {part['group'].nunique()} nhóm nguồn, "
              f"{part['direction'].nunique()} hướng")
    print("\nBài 1 báo: dev 301, test 2.558 (đã loại thêm 6 cặp nhạy cảm nên test của nhóm có thể nhiều hơn khoảng 6).")
    print(df.groupby(["split", "direction"])["label"].agg(["size", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
