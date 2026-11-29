"""Summarise signature-engine alerts (Suricata EVE JSON lines) for one capture.

Prints and saves: total alerts, alerts per signature, time range, busiest source and
destination addresses. Optionally also prints which addresses carry the labelled
attack flows of the same day, so that HOME_NET can be checked against the data.

Usage:
    python -m crossids.alerts_summary --alerts .../alerts.jsonl --out .../summary \
        [--flows /data/crossids/flows/cic2017_improved/wednesday.parquet]
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--alerts", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--flows", type=Path, default=None)
    ap.add_argument("--top", type=int, default=40)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sigs: Counter = Counter()
    meta: dict = {}
    src: Counter = Counter()
    dst: Counter = Counter()
    tuples: set = set()
    first = last = None
    total = bad = 0
    with args.alerts.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if ev.get("event_type") != "alert":
                continue
            total += 1
            a = ev.get("alert", {})
            sid = a.get("signature_id")
            sigs[sid] += 1
            meta.setdefault(sid, (a.get("signature", ""), a.get("category", ""), a.get("severity", "")))
            src[ev.get("src_ip")] += 1
            dst[ev.get("dest_ip")] += 1
            tuples.add((ev.get("src_ip"), ev.get("src_port"), ev.get("dest_ip"),
                        ev.get("dest_port"), ev.get("proto")))
            ts = ev.get("timestamp")
            if ts:
                first = ts if first is None or ts < first else first
                last = ts if last is None or ts > last else last

    with (args.out / "alerts_by_signature.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sid", "alerts", "severity", "category", "signature"])
        for sid, n in sigs.most_common():
            msg, cat, sev = meta[sid]
            w.writerow([sid, n, sev, cat, msg])

    print(f"Alerts: {total:,}   distinct signatures: {len(sigs):,}   "
          f"distinct 5-tuples: {len(tuples):,}   unreadable lines: {bad}")
    print(f"Alert time range (as written by the engine): {first}  ->  {last}")
    print(f"\nTop {args.top} signatures:")
    print(f"{'alerts':>9s}  {'sid':>8s}  sev  signature")
    for sid, n in sigs.most_common(args.top):
        msg, cat, sev = meta[sid]
        print(f"{n:9,d}  {sid!s:>8s}  {sev!s:>3s}  {msg[:95]}")
    print("\nTop alert sources:      " + ", ".join(f"{ip} ({n:,})" for ip, n in src.most_common(6)))
    print("Top alert destinations: " + ", ".join(f"{ip} ({n:,})" for ip, n in dst.most_common(6)))

    if args.flows and args.flows.exists():
        import pandas as pd
        df = pd.read_parquet(args.flows, columns=["Src IP", "Dst IP", "Label", "Timestamp"])
        print(f"\nLabelled flows in {args.flows.name}: {len(df):,}; "
              f"time range {df['Timestamp'].min()} -> {df['Timestamp'].max()}")
        atk = df[(df["Label"] != "BENIGN") & ~df["Label"].str.contains("Attempted")]
        print("Attack flows by label, source and destination address:")
        tab = (atk.groupby(["Label", "Src IP", "Dst IP"]).size().rename("flows")
               .reset_index().sort_values("flows", ascending=False).head(25))
        print(tab.to_string(index=False))
        tab.to_csv(args.out / "attack_flow_addresses.csv", index=False)
    print("\nSUMMARY_DONE")


if __name__ == "__main__":
    main()
