"""Match signature-engine alerts to labelled flows and count detections per class.

An alert and a flow can only be matched when they share the same pair of endpoints
(address and port, in either direction) and the same protocol. Among those flows:

1. contained - the alert time lies inside the flow's lifetime [start, end], with a
   small tolerance after the end. If several flows qualify, the latest-started wins.
2. engine flow start - Suricata raises some alerts only when it times a flow out and
   inspects the remaining stream data (EVE field pkt_src = "stream (flow timeout)"), and
   flow exporters may split a connection differently from the engine. Such alerts are
   matched through the engine's own flow start (EVE flow.start): the first flow of the
   connection that starts at or after that time (minus the tolerance) and before the
   alert. Reported as flow_timeout or engine_flow_start.
3. early - an alert up to the tolerance before a flow's start goes to that flow.

A flow counts as detected at one of these levels (see docs/design.md):
  T1on  a threat-signature alert whose signature is mapped, in the reviewed signature
        map (--signature-map), to the attack family of the flow ("on target")
  T1  at least one threat-signature alert
  T2  T1, or at least one protocol-anomaly engine event
  T3  any alert at all

Counts are given per flow, per connection (flows sharing endpoints, protocol and label)
and per attack episode (a run of same-label flows with no gap longer than --episode-gap).

Usage:
    python -m crossids.match_alerts --alerts .../alerts.jsonl \
        --flows /data/crossids/flows/cic2017_improved/wednesday.parquet --out .../matched
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROTO_NUM = {"TCP": 6, "UDP": 17, "ICMP": 1, "IPV6-ICMP": 58, "ICMPV6": 58, "SCTP": 132}

# Signature-name prefixes that describe context rather than an attack.
INFO_PREFIXES = (
    "ET INFO", "ET DNS", "ET POLICY", "ET HUNTING", "ET USER_AGENTS", "ET GAMES", "ET CHAT",
    "ET P2P", "ET TOR", "ET INAPPROPRIATE", "ET DYN_DNS", "ET FILE_SHARING",
    "ET REMOTE_ACCESS", "ET JA3", "ET ADWARE_PUP", "GPL ICMP", "GPL ICMP_INFO", "GPL INFO",
    "GPL POLICY", "GPL CHAT", "GPL P2P", "GPL GAMES",
    # Snort 3 / Talos rule categories that describe context rather than an attack
    "POLICY-", "APP-DETECT", "PROTOCOL-ICMP", "FILE-IDENTIFY",
)
# Snort 3 built-in events are written "(module) text"; these modules detect attacks.
SNORT_DETECTION_MODULES = ("port_scan",)
# Snort 3 built-in events caused by how the traffic was captured (checksum offload,
# packets cut by the capture length), not by what it contains.
SNORT_NOISE_MARKERS = ("checksum", "captured length")
# Engine events caused by how the traffic was captured, not by what it contains.
NOISE_MARKERS = ("invalid checksum", "Ethertype unknown")


def classify(signature: str) -> str:
    """Return one of: threat, anomaly, info, noise."""
    if signature.startswith("SURICATA"):
        return "noise" if any(m in signature for m in NOISE_MARKERS) else "anomaly"
    if signature.startswith("(") and ")" in signature:          # Snort 3 built-in event
        module = signature[1:signature.index(")")]
        if module in SNORT_DETECTION_MODULES:
            return "threat"
        low = signature.lower()
        return "noise" if any(m in low for m in SNORT_NOISE_MARKERS) else "anomaly"
    if signature.startswith(INFO_PREFIXES):
        return "info"
    return "threat"


def attack_family(label: str) -> str | None:
    """Attack family of a dataset label, used to decide whether a signature is on target."""
    base = str(label).split(" - Attempted")[0]
    if base == "BENIGN":
        return None
    if base.startswith("DoS "):
        return "DoS"
    if base.startswith("Web Attack"):
        return "Web Attack"
    if base in ("FTP-Patator", "SSH-Patator"):
        return "Brute Force"
    if base == "Infiltration - Portscan":
        return "Portscan"
    return base


def load_signature_map(path: Path | None) -> dict[tuple[str, int], set[str]]:
    """(engine, sid) -> set of attack families; family 'none' means mapped but off target."""
    if path is None:
        return {}
    sm = pd.read_csv(path, dtype=str).fillna("")
    out: dict[tuple[str, int], set[str]] = {}
    for r in sm.itertuples():
        fams = {f.strip() for f in str(r.family).split(";") if f.strip() and f.strip() != "none"}
        out[(str(r.engine), int(r.sid))] = fams
    return out


def load_alerts(path: Path) -> tuple[pd.DataFrame, dict[int, str]]:
    ts, sip, sp, dip, dp, proto, sid, fstart, timeout, engine = [], [], [], [], [], [], [], [], [], []
    names: dict[int, str] = {}
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("event_type") != "alert":
                continue
            a = ev["alert"]
            s = int(a["signature_id"])
            names.setdefault(s, a.get("signature", ""))
            ts.append(ev["timestamp"])
            sip.append(ev.get("src_ip", ""))
            dip.append(ev.get("dest_ip", ""))
            sp.append(int(ev.get("src_port", 0) or 0))
            dp.append(int(ev.get("dest_port", 0) or 0))
            proto.append(PROTO_NUM.get(str(ev.get("proto", "")).upper(), -1))
            sid.append(s)
            fstart.append(ev.get("flow", {}).get("start"))
            timeout.append(str(ev.get("pkt_src", "")).startswith("stream"))
            engine.append(ev.get("engine", "suricata"))
    df = pd.DataFrame({"src_ip": sip, "src_port": sp, "dst_ip": dip, "dst_port": dp,
                       "proto": proto, "sid": sid})
    t = pd.to_datetime(pd.Series(ts), format="ISO8601", utc=True).dt.tz_localize(None)
    df["t_us"] = t.astype("datetime64[us]").astype("int64")
    fs = pd.to_datetime(pd.Series(fstart, dtype="object"), format="ISO8601", utc=True, errors="coerce")
    fs_us = fs.dt.tz_localize(None).astype("datetime64[us]").astype("int64")
    df["fstart_us"] = fs_us.where(fs.notna(), -1).to_numpy()
    df["timeout"] = timeout
    df["engine"] = engine
    return df, names


def add_keys(df: pd.DataFrame, ip_ids: dict[str, int], a_ip: str, a_port: str,
             b_ip: str, b_port: str) -> None:
    """Add direction-independent endpoint keys lo/hi (endpoint = address id and port)."""
    for col in (a_ip, b_ip):
        for ip in df[col].unique():
            ip_ids.setdefault(ip, len(ip_ids))
    ea = df[a_ip].map(ip_ids).astype("int64") * 65536 + df[a_port].astype("int64")
    eb = df[b_ip].map(ip_ids).astype("int64") * 65536 + df[b_port].astype("int64")
    df["lo"] = np.minimum(ea, eb)
    df["hi"] = np.maximum(ea, eb)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--alerts", required=True, type=Path)
    ap.add_argument("--flows", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tolerance", type=float, default=1.0, help="seconds added on both sides")
    ap.add_argument("--signature-map", type=Path, default=None,
                    help="CSV with engine,sid,family (reviewed signature -> attack family map)")
    ap.add_argument("--episode-gap", type=float, default=300.0,
                    help="seconds without a same-label flow that end an attack episode")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tol = int(args.tolerance * 1_000_000)

    flows = pd.read_parquet(args.flows, columns=[
        "id", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", "Timestamp",
        "Flow Duration", "Label"])
    flows["Label"] = flows["Label"].astype(str)
    flows["start_us"] = flows["Timestamp"].astype("datetime64[us]").astype("int64")
    flows["end_us"] = flows["start_us"] + flows["Flow Duration"].fillna(0).astype("int64")
    flows["proto"] = flows["Protocol"].astype("int64")
    for c in ("Src IP", "Dst IP"):
        flows[c] = flows[c].astype(str)

    alerts, names = load_alerts(args.alerts)
    tier_of = {sid: classify(name) for sid, name in names.items()}
    alerts["tier"] = alerts["sid"].map(tier_of)

    ip_ids: dict[str, int] = {}
    add_keys(flows, ip_ids, "Src IP", "Src Port", "Dst IP", "Dst Port")
    add_keys(alerts, ip_ids, "src_ip", "src_port", "dst_ip", "dst_port")

    keys = ["lo", "hi", "proto"]
    f = flows[["id", "lo", "hi", "proto", "start_us", "end_us"]].sort_values("start_us")
    f2 = f.rename(columns={"id": "id2", "start_us": "start2"})[["id2", "start2", *keys]]
    a = alerts.sort_values("t_us").reset_index(drop=True)
    a["aid"] = np.arange(len(a))

    # 1. contained: latest flow of the connection that started before the alert
    m = pd.merge_asof(a, f, left_on="t_us", right_on="start_us", by=keys, direction="backward")
    contained = m["id"].notna() & (m["t_us"] <= m["end_us"] + tol)
    m["flow_id"] = m["id"].where(contained)
    m["how"] = np.where(contained, "contained", "unmatched")

    def fill(need: pd.Series, left_key: str, accept, label: str) -> None:
        if not need.any():
            return
        sub = m.loc[need, ["aid", "t_us", "fstart_us", *keys]].copy()
        sub["k"] = sub["fstart_us"] - tol if left_key == "fstart" else sub["t_us"]
        fw = pd.merge_asof(sub.sort_values("k"), f2, left_on="k", right_on="start2", by=keys,
                           direction="forward")
        ok = fw["id2"].notna() & accept(fw)
        got = fw.loc[ok].set_index("aid")["id2"]
        hit = m["aid"].isin(got.index)
        m.loc[hit, "flow_id"] = m.loc[hit, "aid"].map(got)
        m.loc[hit, "how"] = label

    # 2. engine flow start: first recorded flow of the connection starting at/after the
    #    engine's own flow start, before the alert (labelled flow_timeout for alerts the
    #    engine raised at flow timeout, engine_flow_start for all others)
    for is_to, label in ((True, "flow_timeout"), (False, "engine_flow_start")):
        fill(m["flow_id"].isna() & (m["timeout"] == is_to) & (m["fstart_us"] > 0), "fstart",
             lambda fw: fw["start2"] <= fw["t_us"], label)
    # 3. early: alert at most `tol` before the start of the next flow
    fill(m["flow_id"].isna() & ~m["timeout"], "t",
         lambda fw: fw["start2"] - fw["t_us"] <= tol, "early")

    inside = m["flow_id"].notna()
    matched = m[inside].copy()
    matched["flow_id"] = matched["flow_id"].astype("int64")
    how = (m.groupby(["tier", "how"]).size().rename("alerts").reset_index()
           .pivot(index="tier", columns="how", values="alerts").fillna(0).astype("int64"))
    how.to_csv(args.out / "alert_matching_by_rule.csv")

    # ---- alert-level accounting ----
    acc = (m.assign(matched=inside).groupby("tier")
           .agg(alerts=("sid", "size"), matched_to_a_flow=("matched", "sum")).reset_index())
    acc["unmatched"] = acc["alerts"] - acc["matched_to_a_flow"]
    acc.to_csv(args.out / "alert_matching_by_tier.csv", index=False)

    # ---- flow-level detection flags ----
    smap = load_signature_map(args.signature_map)
    lab_of = flows.set_index("id")["Label"]
    matched["family"] = matched["flow_id"].map(lab_of).map(attack_family)
    is_t1 = matched["tier"].eq("threat")
    is_t2 = matched["tier"].isin(["threat", "anomaly"])
    on = np.zeros(len(matched), dtype=bool)
    idx = np.flatnonzero(is_t1.to_numpy())
    sub = matched.iloc[idx]
    on[idx] = [fam is not None and fam in smap.get((eng, sid), ())
               for eng, sid, fam in zip(sub["engine"], sub["sid"], sub["family"])]
    is_on = pd.Series(on, index=matched.index)
    unmapped = (sub[[(e, s) not in smap for e, s in zip(sub["engine"], sub["sid"])]]
                .loc[lambda d: d["family"].notna()]
                .groupby(["engine", "sid"]).agg(alerts=("sid", "size"), flows=("flow_id", "nunique"))
                .reset_index())
    unmapped["signature"] = unmapped["sid"].map(names)
    unmapped.to_csv(args.out / "unmapped_threat_signatures.csv", index=False)
    flags = (matched.assign(t1=is_t1, t1on=is_on, t2=is_t2,
                            t1_first=matched["t_us"].where(is_t1),
                            t1on_first=matched["t_us"].where(is_on),
                            t2_first=matched["t_us"].where(is_t2))
             .groupby("flow_id").agg(alerts=("sid", "size"), t1=("t1", "any"), t1on=("t1on", "any"),
                                     t2=("t2", "any"), t1_first=("t1_first", "min"),
                                     t1on_first=("t1on_first", "min"), t2_first=("t2_first", "min"),
                                     t3_first=("t_us", "min")))
    det = (flows[["id", "Label", "lo", "hi", "proto", "start_us", "end_us"]]
           .merge(flags, left_on="id", right_index=True, how="left"))
    det["alerts"] = det["alerts"].fillna(0).astype("int64")
    det["t1"] = det["t1"].fillna(False).astype(bool)
    det["t1on"] = det["t1on"].fillna(False).astype(bool)
    det["t2"] = det["t2"].fillna(False).astype(bool)
    det["t3"] = det["alerts"] > 0
    det.to_parquet(args.out / "flow_detection.parquet", index=False)

    per = det.groupby("Label").agg(flows=("id", "size"), T1on=("t1on", "sum"), T1=("t1", "sum"),
                                   T2=("t2", "sum"), T3=("t3", "sum")).reset_index()
    for t in ("T1on", "T1", "T2", "T3"):
        per[f"{t}_rate"] = (per[t] / per["flows"]).round(5)
    per = per.sort_values("flows", ascending=False)
    per.to_csv(args.out / "detection_by_label.csv", index=False)

    # ---- per connection: flows sharing endpoints, protocol and label ----
    conn = (det.groupby(["Label", "lo", "hi", "proto"])
            .agg(flows=("id", "size"), t1on=("t1on", "any"), t1=("t1", "any"), t2=("t2", "any"),
                 t3=("t3", "any"))
            .reset_index())
    per_conn = conn.groupby("Label").agg(connections=("flows", "size"), flows=("flows", "sum"),
                                         T1on=("t1on", "sum"), T1=("t1", "sum"), T2=("t2", "sum"),
                                         T3=("t3", "sum")).reset_index()
    for t in ("T1on", "T1", "T2", "T3"):
        per_conn[f"{t}_rate"] = (per_conn[t] / per_conn["connections"]).round(5)
    per_conn = per_conn.sort_values("flows", ascending=False)
    per_conn.to_csv(args.out / "detection_by_label_connection.csv", index=False)

    # ---- per attack episode ----
    gap = int(args.episode_gap * 1_000_000)
    atk = det[det["Label"] != "BENIGN"].sort_values(["Label", "start_us"]).copy()
    new_ep = (atk.groupby("Label")["start_us"].diff() > gap).astype("int64")
    atk["episode"] = new_ep.groupby(atk["Label"]).cumsum() + 1
    atk["conn"] = (atk["lo"].astype(str) + "_" + atk["hi"].astype(str) + "_" + atk["proto"].astype(str))
    ep = (atk.groupby(["Label", "episode"])
          .agg(start_us=("start_us", "min"), end_us=("end_us", "max"), flows=("id", "size"),
               connections=("conn", "nunique"), T1on_flows=("t1on", "sum"), T1_flows=("t1", "sum"),
               T2_flows=("t2", "sum"), T3_flows=("t3", "sum"), t1on_first=("t1on_first", "min"),
               t1_first=("t1_first", "min"), t2_first=("t2_first", "min"))
          .reset_index())
    ep["start"] = pd.to_datetime(ep["start_us"], unit="us").dt.strftime("%Y-%m-%d %H:%M:%S")
    ep["minutes"] = ((ep["end_us"] - ep["start_us"]) / 60e6).round(1)
    for t in ("t1on", "t1", "t2"):
        ep[f"{t[:2].upper() + t[2:]}_delay_s"] = ((ep[f"{t}_first"] - ep["start_us"]) / 1e6).round(1)
    ep = ep[["Label", "episode", "start", "minutes", "flows", "connections", "T1on_flows",
             "T1_flows", "T2_flows", "T3_flows", "T1on_delay_s", "T1_delay_s", "T2_delay_s"]]
    ep.to_csv(args.out / "detection_by_episode.csv", index=False)

    # ---- who sends the packets behind the noise (checksum) alerts ----
    nz = matched[matched["tier"] == "noise"].copy()
    nz["attack_flow"] = nz["flow_id"].map(lab_of).ne("BENIGN")
    by_src = (nz.groupby("src_ip")
              .agg(alerts=("sid", "size"), flows=("flow_id", "nunique"),
                   alerts_on_attack_flows=("attack_flow", "sum")).reset_index()
              .sort_values("alerts", ascending=False))
    by_src["share_of_noise_alerts"] = (by_src["alerts"] / max(len(nz), 1)).round(4)
    by_src.to_csv(args.out / "noise_alerts_by_source.csv", index=False)

    # ---- alerts that matched no flow (noise tier left out) ----
    um = m[~inside & (m["tier"] != "noise")].copy()
    um["time"] = pd.to_datetime(um["t_us"], unit="us").dt.strftime("%H:%M:%S")
    um["signature"] = um["sid"].map(names)
    um["same_endpoints_exist"] = um["id"].notna()
    um = um[["time", "tier", "src_ip", "src_port", "dst_ip", "dst_port", "proto", "sid",
             "signature", "same_endpoints_exist"]].sort_values(["tier", "time"])
    um.to_csv(args.out / "unmatched_alerts.csv", index=False)

    # ---- which signatures fire on which label ----
    sig = (matched.merge(flows[["id", "Label"]], left_on="flow_id", right_on="id")
           .groupby(["Label", "tier", "sid"])
           .agg(alerts=("sid", "size"), flows=("flow_id", "nunique")).reset_index())
    sig["signature"] = sig["sid"].map(names)
    sig = sig.sort_values(["Label", "flows"], ascending=[True, False])
    sig.to_csv(args.out / "signatures_by_label.csv", index=False)

    tiers = pd.DataFrame({"sid": list(names), "tier": [tier_of[s] for s in names],
                          "signature": [names[s] for s in names]}).sort_values(["tier", "sid"])
    tiers.to_csv(args.out / "signature_tiers.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"Flows: {len(flows):,}   alerts: {len(alerts):,}   tolerance: {args.tolerance}s")
    print("\nAlert matching by signature tier:")
    print(acc.to_string(index=False))
    print("\nAlerts by matching rule:")
    print(how.to_string())
    print(f"Signature map: {args.signature_map or 'none given (T1on is always 0)'}; "
          f"threat signatures on attack flows missing from the map: {len(unmapped)}")
    print("\nFlows with at least one alert, by label (T1on threat signature named for the attack; "
          "T1 any threat; T2 threat or anomaly; T3 any):")
    print(per.to_string(index=False))
    print("\nConnections with at least one alert, by label:")
    print(per_conn.to_string(index=False))
    print(f"\nAttack episodes (gap > {args.episode_gap:.0f}s starts a new one); delay = seconds from "
          "episode start to first alert:")
    print(ep.to_string(index=False))
    print("\nSources of the packets behind noise-tier alerts (top 8):")
    print(by_src.head(8).to_string(index=False))
    print(f"\nUnmatched non-noise alerts: {len(um):,}; threat-tier ones:")
    print(um[um["tier"] == "threat"].head(12).to_string(index=False))
    print("\nSignatures on attack flows (top 25 by flows, noise tier left out):")
    top = sig[(sig["Label"] != "BENIGN") & (sig["tier"] != "noise")].sort_values("flows", ascending=False).head(25)
    print(top[["Label", "tier", "flows", "alerts", "sid", "signature"]].to_string(index=False))
    print("\nMost common non-noise signatures on BENIGN flows (top 10):")
    ben = sig[(sig["Label"] == "BENIGN") & (sig["tier"] != "noise")].head(10)
    print(ben[["tier", "flows", "alerts", "sid", "signature"]].to_string(index=False))
    print("\nMATCH_DONE")


if __name__ == "__main__":
    main()
