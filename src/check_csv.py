"""Kiểm tra file CSV điểm theo chuẩn.
Dùng:
    python src/check_csv.py results/halomi_dev__length__20261210.csv
    python src/check_csv.py results/halomi_dev__length__20261210.csv --ids labels/ids_halomi_dev.txt
Trong Python:
    from check_csv import check_csv
    df = check_csv("results/....csv", ids_path="labels/ids_halomi_dev.txt")
"""
import argparse
import math
import re
import sys

import pandas as pd

REQUIRED = ["id", "dataset", "direction", "group", "detector", "score", "pred", "label"]
OPTIONAL = ["time_ms", "model"]  # có thể thêm sau 8 cột bắt buộc, theo thứ tự này
DATASETS = {"halomi_dev", "halomi_test", "thienkim_A", "thienkim_B"}
NAME_RE = re.compile(r"^[A-Za-z0-9_\-]+$")
FILE_RE = re.compile(r"^(?P<dataset>[A-Za-z0-9\-]+(?:_[A-Za-z0-9\-]+)*?)__(?P<detector>[A-Za-z0-9\-_]+?)__(?P<date>\d{8})\.csv$")


def check_csv(path, ids_path=None):
    """Đọc file, ném ValueError nếu sai chuẩn, trả về DataFrame nếu đúng."""
    errors = []
    df = pd.read_csv(path, encoding="utf-8", dtype={"id": str, "dataset": str, "direction": str,
                                                    "group": str, "detector": str, "model": str})

    cols = list(df.columns)
    if cols[:len(REQUIRED)] != REQUIRED:
        raise ValueError(f"Sai cột. 8 cột đầu phải đúng thứ tự: {REQUIRED}. Đang có: {cols}")
    extra = cols[len(REQUIRED):]
    if extra != [c for c in OPTIONAL if c in extra]:
        raise ValueError(f"Cột thêm chỉ được là {OPTIONAL} (theo thứ tự này). Đang có thêm: {extra}")

    if df["group"].isna().any() or (df["group"].str.strip() == "").any():
        errors.append("Cột `group` có ô trống (dùng để bootstrap theo nguồn).")
    if "time_ms" in df:
        t = pd.to_numeric(df["time_ms"], errors="coerce")
        if (df["time_ms"].notna() & (t.isna() | (t < 0))).any():
            errors.append("`time_ms` phải là số không âm hoặc để trống.")

    if df["id"].isna().any() or (df["id"].str.strip() == "").any():
        errors.append("Có `id` trống.")
    if df["id"].duplicated().any():
        dup = df.loc[df["id"].duplicated(), "id"].head(3).tolist()
        errors.append(f"`id` bị trùng, ví dụ: {dup}")

    for col in ["dataset", "detector"]:
        if df[col].isna().any():
            errors.append(f"Cột `{col}` có ô trống.")
        elif df[col].nunique() != 1:
            errors.append(f"Mỗi file chỉ một `{col}`, đang có: {df[col].unique().tolist()}")
        elif not NAME_RE.match(df[col].iloc[0]):
            errors.append(f"`{col}` chỉ gồm chữ không dấu, số, gạch dưới, gạch nối: {df[col].iloc[0]!r}")
    if "dataset" in df and df["dataset"].nunique() == 1 and df["dataset"].iloc[0] not in DATASETS:
        errors.append(f"`dataset` phải là một trong {sorted(DATASETS)}, đang là {df['dataset'].iloc[0]!r}")
    if df["direction"].isna().any():
        errors.append("Cột `direction` có ô trống.")

    score = pd.to_numeric(df["score"], errors="coerce")
    if score.isna().any():
        errors.append(f"`score` phải là số và không để trống ({int(score.isna().sum())} ô lỗi).")
    elif not all(math.isfinite(x) for x in score):
        errors.append("`score` có giá trị vô hạn (inf).")

    for col in ["pred", "label"]:
        vals = pd.to_numeric(df[col], errors="coerce")
        bad = df[col].notna() & ~vals.isin([0, 1])
        if bad.any():
            errors.append(f"`{col}` chỉ nhận 0, 1 hoặc để trống ({int(bad.sum())} ô lỗi).")

    if ids_path:
        with open(ids_path, encoding="utf-8") as f:
            expected = {line.strip() for line in f if line.strip()}
        got = set(df["id"].dropna())
        missing, extra = expected - got, got - expected
        if missing:
            errors.append(f"Thiếu {len(missing)} id so với danh sách chuẩn, ví dụ: {sorted(missing)[:3]}")
        if extra:
            errors.append(f"Thừa {len(extra)} id không có trong danh sách chuẩn, ví dụ: {sorted(extra)[:3]}")

    name = path.replace("\\", "/").split("/")[-1]
    m = FILE_RE.match(name)
    if not m:
        errors.append(f"Tên file nên có dạng <dataset>__<detector>__<yyyymmdd>.csv, đang là {name!r}")
    elif len(df) and df["dataset"].nunique() == 1 and df["detector"].nunique() == 1:
        if m.group("dataset") != df["dataset"].iloc[0] or m.group("detector") != df["detector"].iloc[0]:
            errors.append("Tên file không khớp cột `dataset`/`detector` bên trong.")

    if errors:
        raise ValueError("File sai chuẩn:\n- " + "\n- ".join(errors))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--ids", default=None, help="file txt, mỗi dòng một id chuẩn")
    a = ap.parse_args()
    try:
        d = check_csv(a.path, a.ids)
    except ValueError as e:
        print(e)
        sys.exit(1)
    print(f"OK: {len(d)} dòng, dataset={d['dataset'].iloc[0]}, detector={d['detector'].iloc[0]}")
    from check_csv import check_csv
    df = check_csv("results/....csv", ids_path="labels/ids_halomi_dev.txt")
