"""Convert an improved CIC release (Liu et al., CNS 2022) to Parquet.

Works for CIC-IDS2017 and CSE-CIC-IDS2018 improved, which share one column layout.

Reads the five daily CSVs straight from CICIDS2017_improved.zip in chunks (the server
has 13 GiB of RAM), enforces one schema, writes one Parquet file per day and a table
of label counts.

Usage:
    python -m crossids.prepare_cic2017 \
        --zip /data/crossids/raw/corrected/CICIDS2017_improved.zip \
        --out /data/crossids/flows/cic2017_improved
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

STRING_COLS = ["Flow ID", "Src IP", "Dst IP", "Label"]
INT_COLS = ["id", "Src Port", "Dst Port", "Protocol", "Attempted Category"]
TIME_COL = "Timestamp"
CHUNK_ROWS = 200_000


def build_dtypes(columns: list[str]) -> dict[str, str]:
    """Strings and identifiers keep their type; every other column is a float feature."""
    dtypes: dict[str, str] = {}
    for col in columns:
        if col == TIME_COL or col in STRING_COLS:
            dtypes[col] = "string"
        elif col in INT_COLS:
            dtypes[col] = "int64"
        else:
            dtypes[col] = "float64"
    return dtypes


def convert_day(zf: zipfile.ZipFile, member: str, out_dir: Path) -> pd.DataFrame:
    """Convert one CSV inside the zip to Parquet. Returns its label counts."""
    day = Path(member).stem.lower()
    target = out_dir / f"{day}.parquet"
    with zf.open(member) as raw:
        header = pd.read_csv(io.TextIOWrapper(raw, encoding="utf-8"), nrows=0)
    columns = [c.strip() for c in header.columns]
    missing = [c for c in STRING_COLS + INT_COLS + [TIME_COL] if c not in columns]
    if missing:
        raise ValueError(f"{member}: expected columns not found: {missing}")
    dtypes = build_dtypes(columns)

    writer = None
    counts: list[pd.DataFrame] = []
    rows = 0
    bad_times = 0
    with zf.open(member) as raw:
        reader = pd.read_csv(
            io.TextIOWrapper(raw, encoding="utf-8"),
            header=0, names=columns, dtype=dtypes, chunksize=CHUNK_ROWS,
        )
        for chunk in reader:
            ts = pd.to_datetime(chunk[TIME_COL], format="ISO8601", errors="coerce")
            bad_times += int(ts.isna().sum())
            chunk[TIME_COL] = ts.astype("datetime64[us]")
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(target, table.schema, compression="zstd")
            writer.write_table(table.cast(writer.schema))
            counts.append(
                chunk.groupby(["Label", "Attempted Category"], observed=True)
                .size().rename("flows").reset_index()
            )
            rows += len(chunk)
    if writer is not None:
        writer.close()
    print(f"{day}: {rows:,} flows, {len(columns)} columns, "
          f"{bad_times} unparsed timestamps -> {target}")
    out = pd.concat(counts).groupby(["Label", "Attempted Category"], as_index=False)["flows"].sum()
    out.insert(0, "day", day)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    all_counts = []
    with zipfile.ZipFile(args.zip) as zf:
        members = sorted(m for m in zf.namelist() if m.lower().endswith(".csv"))
        if not members:
            raise SystemExit(f"No CSV files inside {args.zip}")
        for member in members:
            all_counts.append(convert_day(zf, member, args.out))

    counts = pd.concat(all_counts, ignore_index=True)
    counts.to_csv(args.out / "label_counts_by_day.csv", index=False)
    total = (counts.groupby(["Label", "Attempted Category"], as_index=False)["flows"].sum()
             .sort_values("flows", ascending=False))
    total.to_csv(args.out / "label_counts.csv", index=False)
    print(f"\nTotal flows: {int(total['flows'].sum()):,}")
    print(total.to_string(index=False))


if __name__ == "__main__":
    main()
