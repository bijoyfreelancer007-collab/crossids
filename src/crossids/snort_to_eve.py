"""Convert Snort 3 alert_json output into the EVE-like alert lines used by CrossIDS.

Snort 3 is run with
    -A alert_json --lua "alert_json = { file = true, fields = '<FIELDS>' }"
where FIELDS is the constant below. Time is taken from "seconds" (epoch, independent of
the server's time zone) plus the microsecond part of "timestamp". "flowstart_time" is
passed on as the engine's own flow start, so that match_alerts can attribute alerts
whose timestamp is later than the traffic.

Signature ids: text rules (gid 1) keep their sid; built-in decoder/inspector events
(gid != 1) become gid * 10,000,000 + sid so that they cannot collide.

Usage:
    python -m crossids.snort_to_eve --snort .../alert_json.txt --out .../alerts.jsonl
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

FIELDS = ("seconds timestamp pkt_gen proto src_addr src_port dst_addr dst_port "
          "gid sid rev msg class priority action flowstart_time")


def iso(epoch_us: int) -> str:
    dt = datetime.fromtimestamp(epoch_us / 1_000_000, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f") + "+0000"


def micro(ts: str) -> int:
    """Microsecond part of a Snort timestamp such as '07/05-11:42:43.664842'."""
    if "." not in ts:
        return 0
    frac = "".join(ch for ch in ts.rsplit(".", 1)[1] if ch.isdigit())[:6]
    return int(frac.ljust(6, "0")) if frac else 0


def as_int(value, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def convert(line: str) -> dict | None:
    ev = json.loads(line)
    if "seconds" not in ev:
        raise KeyError("seconds")
    t_us = as_int(ev["seconds"]) * 1_000_000 + micro(str(ev.get("timestamp", "")))
    gid, sid = as_int(ev.get("gid"), 1), as_int(ev.get("sid"))
    msg = str(ev.get("msg", "")).strip().strip('"')
    out = {
        "timestamp": iso(t_us),
        "event_type": "alert",
        "engine": "snort3",
        "src_ip": ev.get("src_addr", ""),
        "dest_ip": ev.get("dst_addr", ""),
        "proto": str(ev.get("proto", "")).upper(),
        "pkt_src": str(ev.get("pkt_gen", "")),
        "alert": {
            "signature_id": sid if gid == 1 else gid * 10_000_000 + sid,
            "signature": msg,
            "gid": gid, "sid": sid, "rev": as_int(ev.get("rev")),
            "category": ev.get("class", ""), "severity": ev.get("priority", ""),
        },
    }
    if ev.get("src_port") not in (None, ""):
        out["src_port"] = as_int(ev["src_port"])
        out["dest_port"] = as_int(ev.get("dst_port"))
    fst = ev.get("flowstart_time")
    if fst not in (None, "", 0, "0"):
        try:
            out["flow"] = {"start": iso(int(float(fst) * 1_000_000))}
        except (TypeError, ValueError):
            pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--snort", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    n = bad = with_flow = 0
    with args.snort.open(encoding="utf-8", errors="replace") as src, \
            args.out.open("w", encoding="utf-8") as dst:
        for line in src:
            line = line.strip()
            if not line:
                continue
            try:
                ev = convert(line)
            except (json.JSONDecodeError, KeyError, ValueError):
                bad += 1
                if bad <= 3:
                    print(f"Could not convert: {line[:200]}")
                continue
            n += 1
            with_flow += "flow" in ev
            dst.write(json.dumps(ev) + "\n")
    print(f"Converted {n:,} Snort alerts ({with_flow:,} with engine flow start); "
          f"{bad:,} lines could not be read")


if __name__ == "__main__":
    main()
