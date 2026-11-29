"""Convert CIC-UNSW-NB15 (CICFlowMeter features of UNSW-NB15, UNB CIC) to Parquet.

Input: CICFlowMeter_out.csv from https://www.unb.ca/cic/datasets/cic-unsw-nb15.html, i.e.
the full CICFlowMeter output with the 5-tuple and one label per flow (Benign or one of
nine UNSW-NB15 attack categories). The smaller Data.csv / Label.csv pair is an 80/20
benign subsample without addresses, so it is not used.

The output has the same layout as the improved CIC releases (prepare_cic2017.py), so
crossds.py, shift.py and mitigate.py read it unchanged:
  * "Benign" becomes "BENIGN"; attack categories keep their names;
  * an "id" column (row number in the CSV) and "Attempted Category" = -1 are added;
  * one Parquet file per capture day (UNSW-NB15: 2015-01-22, and 2015-02-17 running past midnight into 02-18),
    plus label_counts.csv and label_counts_by_day.csv.
The extractor is the original CICFlowMeter, not the corrected one of the improved CIC
releases. It lacks "Fwd RST Flags", "Bwd RST Flags", "ICMP Code", "ICMP Type" and
"Total TCP Flow Time" (77 of the 82 features are shared); cross-dataset runs therefore use
--common-features. Repeated header lines inside the CSV are dropped.

Usage:
    python -m crossids.prepare_cic_unsw --csv /data/crossids/raw/cic_unsw/CICFlowMeter_out.csv \
        --out /data/crossids/flows/cic_unsw
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

STRING_COLS = ["Flow ID", "Src IP", "Dst IP", "Label"]
INT_COLS = ["id", "Src Port", "Dst Port", "Protocol", "Attempted Category"]
TIME_COL = "Timestamp"
CHUNK_ROWS = 200_000
TIME_FORMATS = ["%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"]


def parse_time(s: pd.Series) -> pd.Series:
    ts = pd.Series(pd.NaT, index=s.index, dtype="datetime64[us]")
    for fmt in TIME_FORMATS:
        todo = ts.isna()
        if not todo.any():
            break
        ts[todo] = pd.to_datetime(s[todo], format=fmt, errors="coerce")
    return ts


def clean(chunk: pd.DataFrame, start_id: int) -> tuple[pd.DataFrame, int]:
    chunk = chunk[chunk["Label"] != "Label"].copy()           # repeated header lines
    bad = 0
    chunk.insert(0, "id", np.arange(start_id, start_id + len(chunk), dtype="int64"))
    for c in chunk.columns:
        if c in STRING_COLS:
            chunk[c] = chunk[c].astype("string").str.strip()
        elif c == TIME_COL:
            chunk[c] = parse_time(chunk[c].astype("string").str.strip())
            bad += int(chunk[c].isna().sum())
        elif c in INT_COLS:
            chunk[c] = pd.to_numeric(chunk[c], errors="coerce").fillna(-1).astype("int64")
        elif c != "id":
            chunk[c] = pd.to_numeric(chunk[c], errors="coerce").astype("float64")
    chunk["Label"] = chunk["Label"].replace({"Benign": "BENIGN", "benign": "BENIGN"})
    chunk["Attempted Category"] = np.int64(-1)
    return chunk, bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        shutil.rmtree(args.out)                                # never append to old output
    args.out.mkdir(parents=True)

    writers: dict[str, pq.ParquetWriter] = {}
    schema = None
    counts, rows, bad_times, next_id = [], 0, 0, 0
    for raw in pd.read_csv(args.csv, dtype=str, chunksize=CHUNK_ROWS, skipinitialspace=True):
        raw.columns = [c.strip() for c in raw.columns]
        chunk, bad = clean(raw, next_id)
        next_id += len(raw)
        bad_times += bad
        day = chunk[TIME_COL].dt.strftime("%Y-%m-%d").fillna("unknown_day")
        for d, part in chunk.groupby(day, sort=True):
            tbl = pa.Table.from_pandas(part, preserve_index=False)
            if schema is None:
                schema = tbl.schema
            if d not in writers:
                writers[d] = pq.ParquetWriter(args.out / f"{d}.parquet", schema, compression="zstd")
            writers[d].write_table(tbl.cast(schema))
            counts.append(part.groupby(["Label", "Attempted Category"]).size().rename("flows")
                          .reset_index().assign(day=d))
        rows += len(chunk)
        print(f"{rows:,} flows converted", flush=True)
    for w in writers.values():
        w.close()

    c = pd.concat(counts).groupby(["day", "Label", "Attempted Category"], as_index=False)["flows"].sum()
    c.to_csv(args.out / "label_counts_by_day.csv", index=False)
    total = (c.groupby(["Label", "Attempted Category"], as_index=False)["flows"].sum()
             .sort_values("flows", ascending=False))
    total.to_csv(args.out / "label_counts.csv", index=False)
    print(f"\nTotal flows: {rows:,}; days: {sorted(writers)}; unparsed timestamps: {bad_times}")
    print(c.pivot_table(index="Label", columns="day", values="flows", aggfunc="sum", fill_value=0).to_string())
    print("\nPREPARE_UNSW_DONE")


if __name__ == "__main__":
    main()
