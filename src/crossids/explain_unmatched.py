"""Explain alerts that matched no flow although a flow with the same endpoints exists.

For each such alert, finds the flow of the same connection that started last before the
alert and reports how long after that flow's recorded end the alert occurred. The
distribution of these gaps shows which matching tolerance is defensible.

Usage:
    python -m crossids.explain_unmatched --unmatched .../matched/unmatched_alerts.csv \
        --flows /data/crossids/flows/cic2017_improved/wednesday.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def key(ip_a, port_a, ip_b, port_b, proto) -> pd.Series:
    a = ip_a.astype(str) + ":" + port_a.astype(str)
    b = ip_b.astype(str) + ":" + port_b.astype(str)
    lo = np.where(a <= b, a, b)
    hi = np.where(a <= b, b, a)
    return pd.Series(lo, index=ip_a.index) + "|" + pd.Series(hi, index=ip_a.index) + "|" + proto.astype(str)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--unmatched", required=True, type=Path)
    ap.add_argument("--flows", required=True, type=Path)
    args = ap.parse_args()

    um = pd.read_csv(args.unmatched)
    um = um[um["same_endpoints_exist"]].copy()
    flows = pd.read_parquet(args.flows, columns=[
        "id", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", "Timestamp",
        "Flow Duration", "Label"])
    day = flows["Timestamp"].min().normalize()
    um["t"] = day + pd.to_timedelta(um["time"])
    um["key"] = key(um["src_ip"], um["src_port"], um["dst_ip"], um["dst_port"], um["proto"])
    flows["key"] = key(flows["Src IP"], flows["Src Port"], flows["Dst IP"], flows["Dst Port"],
                       flows["Protocol"])
    f = flows[flows["key"].isin(set(um["key"]))].copy()
    f["start"] = f["Timestamp"]
    f["end"] = f["start"] + pd.to_timedelta(f["Flow Duration"].fillna(0), unit="us")
    f["Label"] = f["Label"].astype(str)

    prev = pd.merge_asof(um.sort_values("t"), f.sort_values("start")[["key", "id", "start", "end", "Label"]],
                         left_on="t", right_on="start", by="key", direction="backward")
    nxt = pd.merge_asof(um.sort_values("t"), f.sort_values("start")[["key", "start"]]
                        .rename(columns={"start": "next_start"}),
                        left_on="t", right_on="next_start", by="key", direction="forward")
    prev["gap_after_end_s"] = (prev["t"] - prev["end"]).dt.total_seconds()
    prev["next_flow_in_s"] = (nxt["next_start"].to_numpy() - prev["t"].to_numpy()) / np.timedelta64(1, "s")
    prev["prev_flow_minutes"] = ((prev["end"] - prev["start"]).dt.total_seconds() / 60).round(2)

    g = prev["gap_after_end_s"].dropna()
    print(f"Unmatched alerts with existing endpoints: {len(um):,}; with an earlier flow: {len(g):,}; "
          f"alert before the first flow of its connection: {int(prev['gap_after_end_s'].isna().sum()):,}")
    print("Seconds between the recorded end of the previous flow and the alert:")
    for q in (0.10, 0.50, 0.90, 0.99, 1.00):
        print(f"  {int(q * 100):3d}th percentile: {g.quantile(q):10.1f}")
    for lim in (5, 60, 120, 600):
        print(f"  within {lim:4d} s of the flow end: {int((g <= lim).sum()):,} of {len(g):,}")
    print("\nLabel of the previous flow of the same connection:")
    print(prev["Label"].value_counts().to_string())
    print("\nDuration (minutes) of that previous flow:")
    print(prev["prev_flow_minutes"].describe()[["min", "50%", "max"]].round(2).to_string())
    print("\nThreat-tier alerts in detail:")
    cols = ["time", "src_port", "sid", "Label", "prev_flow_minutes", "gap_after_end_s", "next_flow_in_s"]
    print(prev[prev["tier"] == "threat"][cols].to_string(index=False))
    print("\nBy signature (count, median gap in seconds):")
    print(prev.groupby("signature")["gap_after_end_s"].agg(["size", "median"]).round(1)
          .sort_values("size", ascending=False).head(8).to_string())
    print("\nEXPLAIN_DONE")


if __name__ == "__main__":
    main()
