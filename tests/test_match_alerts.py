"""Ground-truth test for alert-to-flow matching. Run: PYTHONPATH=src python tests/test_match_alerts.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

T0 = pd.Timestamp("2017-07-05 12:00:00")


def flow(i, s, sp, d, dp, p, start, dur, lab):
    return {"id": i, "Src IP": s, "Src Port": sp, "Dst IP": d, "Dst Port": dp, "Protocol": p,
            "Timestamp": T0 + pd.Timedelta(seconds=start), "Flow Duration": int(dur * 1e6), "Label": lab}


def stamp(sec):
    return (T0 + pd.Timedelta(seconds=sec)).strftime("%Y-%m-%dT%H:%M:%S.%f") + "+0000"


def alert(sec, s, sp, d, dp, proto, sid, msg, timeout_flow_start=None):
    e = {"timestamp": stamp(sec), "event_type": "alert", "src_ip": s, "dest_ip": d, "proto": proto,
         "pkt_src": "wire/pcap", "alert": {"signature_id": sid, "signature": msg}}
    if timeout_flow_start is not None:   # raised at flow timeout: late timestamp, own flow start
        e["pkt_src"] = "stream (flow timeout)"
        e["flow"] = {"start": stamp(timeout_flow_start)}
    if sp is not None:
        e["src_port"], e["dest_port"] = sp, dp
    return json.dumps(e)


FLOWS = [
    flow(1, "172.16.0.1", 5000, "192.168.10.50", 80, 6, 0, 10, "DoS Hulk"),
    flow(2, "172.16.0.1", 5001, "192.168.10.50", 80, 6, 0, 10, "DoS Hulk"),
    flow(3, "172.16.0.1", 5002, "192.168.10.50", 80, 6, 0, 10, "DoS Hulk"),
    flow(4, "172.16.0.1", 5003, "192.168.10.50", 80, 6, 0, 10, "DoS Hulk"),
    flow(5, "172.16.0.1", 6000, "192.168.10.51", 444, 6, 0, 5, "Heartbleed"),
    flow(6, "172.16.0.1", 6000, "192.168.10.51", 444, 6, 18, 10, "Heartbleed"),
    flow(7, "192.168.10.5", 7000, "8.8.8.8", 53, 17, 0, 2, "BENIGN"),
    flow(8, "192.168.10.5", 7001, "8.8.8.8", 53, 17, 0, 2, "BENIGN"),
    flow(9, "192.168.10.6", 0, "192.168.10.7", 0, 1, 0, 2, "BENIGN"),
    flow(10, "172.16.0.1", 5004, "192.168.10.50", 80, 6, 0, 10, "DoS Hulk - Attempted"),
    # 11 and 12 reuse the same endpoints 300 s apart; 13 reuses a busy tuple (see alerts)
    flow(11, "172.16.0.1", 5005, "192.168.10.50", 80, 6, 0, 5, "DoS Slowhttptest"),
    flow(12, "172.16.0.1", 5005, "192.168.10.50", 80, 6, 300, 5, "DoS Slowhttptest"),
    flow(13, "172.16.0.1", 5006, "192.168.10.50", 80, 6, 0, 5, "DoS Slowloris"),
    flow(14, "172.16.0.1", 5006, "192.168.10.50", 80, 6, 30, 5, "DoS Slowloris"),
]
WEB = "ET WEB_SERVER Unusually Fast HTTP Requests"
ALERTS = [
    alert(3, "172.16.0.1", 5000, "192.168.10.50", 80, "TCP", 2014103, WEB),            # threat, inside flow 1
    alert(4, "172.16.0.1", 5000, "192.168.10.50", 80, "TCP", 2200074, "SURICATA TCPv4 invalid checksum"),
    alert(5, "192.168.10.50", 80, "172.16.0.1", 5001, "TCP", 2221036,                  # anomaly, reverse direction
          "SURICATA HTTP Response excessive header repetition"),
    alert(6, "172.16.0.1", 5002, "192.168.10.50", 80, "TCP", 2200074, "SURICATA TCPv4 invalid checksum"),
    alert(20, "172.16.0.1", 6000, "192.168.10.51", 444, "TCP", 2018377, "ET EXPLOIT Possible OpenSSL HeartBleed"),
    alert(1, "192.168.10.5", 7000, "8.8.8.8", 53, "UDP", 2027758, "ET DNS Query for .cc TLD"),
    alert(32, "192.168.10.5", 7001, "8.8.8.8", 53, "UDP", 2027758, "ET DNS Query for .cc TLD"),  # 30 s after flow end
    alert(1, "192.168.10.6", None, "192.168.10.7", None, "ICMP", 2100366, "GPL ICMP PING *NIX"),
    alert(-0.5, "172.16.0.1", 5004, "192.168.10.50", 80, "TCP", 2014103, WEB),         # 0.5 s early, within tolerance
    alert(3, "10.9.9.9", 1, "10.9.9.8", 2, "TCP", 2014103, WEB),                       # no such flow
    alert(3, "172.16.0.1", 5003, "192.168.10.50", 80, "UDP", 2014103, WEB),            # right endpoints, wrong protocol
    # raised at flow timeout, 600 s late; the engine's flow began at 0.2 s -> flow 11, not 12
    alert(600, "172.16.0.1", 5005, "192.168.10.50", 80, "TCP", 2014103, WEB, timeout_flow_start=0.2),
    # flow-timeout alert whose engine flow started after every recorded flow -> unmatched
    alert(900, "172.16.0.1", 5005, "192.168.10.50", 80, "TCP", 2014103, WEB, timeout_flow_start=700),
    # packet alert inside flow 13; flow 14 starts 26 s later and must not take it
    alert(4, "172.16.0.1", 5006, "192.168.10.50", 80, "TCP", 2014103, WEB),
    "{not json",
]
# flow id -> (T1, T2, T3)
EXPECTED = {1: (1, 1, 1), 2: (0, 1, 1), 3: (0, 0, 1), 4: (0, 0, 0), 5: (0, 0, 0), 6: (1, 1, 1),
            7: (0, 0, 1), 8: (0, 0, 0), 9: (0, 0, 1), 10: (1, 1, 1),
            11: (1, 1, 1), 12: (0, 0, 0), 13: (1, 1, 1), 14: (0, 0, 0)}


def run(tmp, tolerance):
    out = tmp / f"out_{tolerance}"
    subprocess.run([sys.executable, "-W", "ignore", "-m", "crossids.match_alerts",
                    "--alerts", str(tmp / "alerts.jsonl"), "--flows", str(tmp / "day.parquet"),
                    "--out", str(out), "--tolerance", str(tolerance)], check=True, capture_output=True)
    return out


def test_matching():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pd.DataFrame(FLOWS).to_parquet(tmp / "day.parquet", index=False)
        (tmp / "alerts.jsonl").write_text("\n".join(ALERTS) + "\n")
        subprocess.run([sys.executable, "-W", "ignore", "-m", "crossids.match_alerts",
                        "--alerts", str(tmp / "alerts.jsonl"), "--flows", str(tmp / "day.parquet"),
                        "--out", str(tmp / "out")], check=True, capture_output=True)
        det = pd.read_parquet(tmp / "out" / "flow_detection.parquet").set_index("id")
        for fid, exp in EXPECTED.items():
            got = tuple(int(det.loc[fid, c]) for c in ("t1", "t2", "t3"))
            assert got == exp, f"flow {fid}: expected {exp}, got {got}"
        acc = pd.read_csv(tmp / "out" / "alert_matching_by_tier.csv").set_index("tier")
        assert int(acc.loc["threat", "unmatched"]) == 3
        rule = pd.read_csv(tmp / "out" / "alert_matching_by_rule.csv").set_index("tier")
        assert int(rule.loc["threat", "flow_timeout"]) == 1 and int(rule.loc["threat", "early"]) == 1
        # a large tolerance must not move the alert in flow 13 to the later flow 14
        det60 = pd.read_parquet(run(tmp, 60) / "flow_detection.parquet").set_index("id")
        assert bool(det60.loc[13, "t1"]) and not bool(det60.loc[14, "t1"])
        assert int(acc.loc["info", "unmatched"]) == 1
        # on-target level: the DoS-tool rule is mapped to DoS, the Heartbleed rule to 'none'
        (tmp / "map.csv").write_text("engine,sid,family\nsuricata,2014103,DoS;DDoS\nsuricata,2018377,none\n")
        out_map = tmp / "out_map"
        subprocess.run([sys.executable, "-W", "ignore", "-m", "crossids.match_alerts",
                        "--alerts", str(tmp / "alerts.jsonl"), "--flows", str(tmp / "day.parquet"),
                        "--out", str(out_map), "--signature-map", str(tmp / "map.csv")],
                       check=True, capture_output=True)
        dm = pd.read_parquet(out_map / "flow_detection.parquet").set_index("id")
        for fid in (1, 10, 11, 13):          # DoS flows hit by the DoS-tool rule
            assert bool(dm.loc[fid, "t1on"]), fid
        assert bool(dm.loc[6, "t1"]) and not bool(dm.loc[6, "t1on"])   # Heartbleed rule mapped 'none'
        assert int(dm["t1on"].sum()) == 4
        assert len(pd.read_csv(out_map / "unmapped_threat_signatures.csv")) == 0
        assert int(det["t1on"].sum()) == 0   # no map given -> T1on stays 0
        um1 = pd.read_csv(tmp / "out" / "unmapped_threat_signatures.csv")
        assert set(um1["sid"]) == {2014103, 2018377}
        epm = pd.read_csv(out_map / "detection_by_episode.csv").set_index("Label")
        assert float(epm.loc["DoS Hulk", "T1on_delay_s"]) == 3.0
        # per connection: the two Heartbleed flows are one connection, detected at T1
        con = pd.read_csv(tmp / "out" / "detection_by_label_connection.csv").set_index("Label")
        assert int(con.loc["Heartbleed", "connections"]) == 1 and int(con.loc["Heartbleed", "T1"]) == 1
        assert int(con.loc["DoS Hulk", "connections"]) == 4 and int(con.loc["DoS Hulk", "T1"]) == 1
        assert int(con.loc["DoS Slowhttptest", "connections"]) == 1 and int(con.loc["DoS Slowhttptest", "T1"]) == 1
        # per episode: flows 5 and 6 start 18 s apart -> one Heartbleed episode, first T1 alert at 20 s
        ep = pd.read_csv(tmp / "out" / "detection_by_episode.csv").set_index("Label")
        assert int(ep.loc["Heartbleed", "episode"]) == 1 and int(ep.loc["Heartbleed", "flows"]) == 2
        assert float(ep.loc["Heartbleed", "T1_delay_s"]) == 20.0
        assert float(ep.loc["DoS Hulk", "T1_delay_s"]) == 3.0
        # noise alerts: both checksum alerts come from 172.16.0.1, both on attack flows
        src = pd.read_csv(tmp / "out" / "noise_alerts_by_source.csv").set_index("src_ip")
        assert int(src.loc["172.16.0.1", "alerts"]) == 2
        assert int(src.loc["172.16.0.1", "alerts_on_attack_flows"]) == 2
        um = pd.read_csv(tmp / "out" / "unmatched_alerts.csv")
        assert len(um) == 4 and int((um["tier"] == "threat").sum()) == 3


if __name__ == "__main__":
    test_matching()
    print("test_matching passed")
