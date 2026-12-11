import argparse
import hashlib
from pathlib import Path

import pandas as pd

DEV_DIRECTIONS = {"deu_Latn_eng_Latn", "eng_Latn_deu_Latn"}
NO_HALLUCINATION = "1_No_hallucination"
HRL_LANGS = {"eng_Latn", "deu_Latn", "arb_Arab", "rus_Cyrl", "spa_Latn", "zho_Hans"}

DEFAULT_TSV_CANDIDATES = [
    Path("/kaggle/input/lm18-data/halomi_full.tsv"),
    Path("data/halomi_full.tsv"),
    Path("../lm18_data/halomi/data/halomi_full.tsv"),
    Path("../lm18_data/halomi/halomi_full.tsv"),
]


def find_default_tsv():
    """Tìm đường dẫn `halomi_full.tsv` mặc định nếu có sẵn trên máy hoặc Kaggle."""
    repo_root = Path(__file__).resolve().parents[1]
    for cand in DEFAULT_TSV_CANDIDATES:
        if cand.is_absolute() and cand.is_file():
            return cand
        resolved = (repo_root / cand).resolve()
        if resolved.is_file():
            return resolved
    return None


def _read_ids(ids_path):
    with open(ids_path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _align_to_ids(df, ids_path):
    expected = _read_ids(ids_path)
    got_set = set(df["id"])
    exp_set = set(expected)
    missing = exp_set - got_set
    extra = got_set - exp_set
    if missing or extra:
        raise ValueError(
            f"Tập ID không khớp với {ids_path}: thiếu {len(missing)} (vd {sorted(missing)[:3]}), "
            f"thừa {len(extra)} (vd {sorted(extra)[:3]})."
        )
    return df.set_index("id").loc[expected].reset_index()


def _annotate_direction_groups(df):
    df["resource_group"] = [
        "HRL" if (s in HRL_LANGS and t in HRL_LANGS) else "LRL"
        for s, t in zip(df["src_lang"], df["tgt_lang"])
    ]
    df["english_centric"] = [
        "EN" if ("eng_Latn" in (s, t)) else "Non-EN"
        for s, t in zip(df["src_lang"], df["tgt_lang"])
    ]
    df["script_pair"] = [
        "Same-script" if s.split("_")[1] == t.split("_")[1] else "Cross-script"
        for s, t in zip(df["src_lang"], df["tgt_lang"])
    ]
    return df


def load_halomi(tsv_path=None, split=None, ids_path=None):
    """Đọc `halomi_full.tsv`, lọc `natural`, tạo cột chuẩn và (tùy chọn) lọc theo `split` / `ids_path`."""
    path = Path(tsv_path) if tsv_path else find_default_tsv()
    if path is None or not path.is_file():
        raise FileNotFoundError(
            "Không tìm thấy `halomi_full.tsv`. Truyền đường dẫn qua `--tsv` hoặc đặt ở một trong: "
            + ", ".join(str(p) for p in DEFAULT_TSV_CANDIDATES)
        )

    df = pd.read_csv(path, sep="\t")
    df["id"] = ["halomi_" + str(i).zfill(5) for i in df.index]
    df["group"] = ["src_" + hashlib.md5(str(s).encode("utf-8")).hexdigest()[:8] for s in df["src_text"]]
    df["label"] = (df["class_hall"] != NO_HALLUCINATION).astype(int)

    df = df[df["perturbation"] == "natural"].copy()
    df["split"] = df["direction"].map(lambda d: "dev" if d in DEV_DIRECTIONS else "test")
    df["dataset"] = df["split"].map(lambda s: f"halomi_{s}")
    df = _annotate_direction_groups(df)

    if split is not None:
        if split not in {"dev", "test"}:
            raise ValueError(f"`split` chỉ nhận 'dev', 'test' hoặc None; đang là {split!r}.")
        df = df[df["split"] == split].copy()

    if ids_path is not None:
        df = _align_to_ids(df, ids_path)

    return df.reset_index(drop=True)


def load_meta_csv(meta_path, dataset=None, ids_path=None):
    """Đọc bảng `meta_<dataset>.csv` có sẵn (HalOmi hoặc Thiên kim) để chạy các detector."""
    df = pd.read_csv(meta_path, encoding="utf-8", dtype={"id": str, "group": str, "direction": str})
    if dataset is not None:
        df["dataset"] = dataset
    elif "dataset" not in df.columns:
        name = Path(meta_path).stem
        df["dataset"] = name[5:] if name.startswith("meta_") else name
    if ids_path is not None:
        df = _align_to_ids(df, ids_path)
    return df.reset_index(drop=True)


def direction_stats(df):
    """Bảng thống kê từng hướng dịch (số cặp, số âm/dương, tỷ lệ bịa, phân bố mức độ, nhóm)."""
    rows = []
    for (split, direction), g in df.groupby(["split", "direction"], sort=True):
        counts = g["class_hall"].value_counts()
        n = len(g)
        n_pos = int(g["label"].sum())
        n_neg = int(n - n_pos)
        rows.append({
            "split": split,
            "direction": direction,
            "n": n,
            "n_neg": n_neg,
            "n_pos": n_pos,
            "pos_rate_pct": round(100.0 * n_pos / n, 2) if n else 0.0,
            "n_small": int(counts.get("2_Small_hallucination", 0)),
            "n_partial": int(counts.get("3_Partial_hallucination", 0)),
            "n_full": int(counts.get("4_Full_hallucination", 0)),
            "n_groups": int(g["group"].nunique()),
            "resource_group": g["resource_group"].iloc[0],
            "english_centric": g["english_centric"].iloc[0],
            "script_pair": g["script_pair"].iloc[0],
        })
    return pd.DataFrame(rows).sort_values(["split", "direction"]).reset_index(drop=True)


def _summarize_by(df, col):
    rows = []
    for key, g in df.groupby(col, sort=True):
        n = len(g)
        n_pos = int(g["label"].sum())
        rows.append({
            col: key,
            "n_directions": int(g["direction"].nunique()),
            "n": n,
            "n_neg": int(n - n_pos),
            "n_pos": n_pos,
            "pos_rate_pct": round(100.0 * n_pos / n, 2) if n else 0.0,
            "n_groups": int(g["group"].nunique()),
        })
    return pd.DataFrame(rows)


def group_stats(df):
    """Thống kê tổng hợp theo tập (dev/test) và theo nhóm phân tích của báo cáo trên tập test."""
    test_df = df[df["split"] == "test"]
    out = {"by_split": _summarize_by(df, "split")}
    if len(test_df):
        out["test_by_resource"] = _summarize_by(test_df, "resource_group")
        out["test_by_english"] = _summarize_by(test_df, "english_centric")
        out["test_by_script"] = _summarize_by(test_df, "script_pair")
    return out


def main():
    ap = argparse.ArgumentParser(description="Đọc HalOmi và in bảng thống kê.")
    ap.add_argument("--tsv", default=None, help="Đường dẫn tới halomi_full.tsv")
    ap.add_argument("--split", choices=["dev", "test"], default=None)
    ap.add_argument("--ids", default=None, help="File ids_halomi_*.txt để đối chiếu/khớp thứ tự")
    ap.add_argument("--out-stats", default=None, help="Nếu truyền, lưu bảng thống kê hướng dịch ra CSV")
    a = ap.parse_args()

    df = load_halomi(a.tsv, split=a.split, ids_path=a.ids)
    dir_df = direction_stats(df)
    print("=== Thống kê theo hướng dịch (HalOmi natural) ===")
    print(dir_df.to_string(index=False))

    for title, tbl in group_stats(df).items():
        print(f"\n=== {title} ===")
        print(tbl.to_string(index=False))

    if a.out_stats:
        out_path = Path(a.out_stats)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        dir_df.to_csv(out_path, index=False, encoding="utf-8")
        print(f"\nĐã lưu bảng thống kê: {out_path}")


if __name__ == "__main__":
    main()
