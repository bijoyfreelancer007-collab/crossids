"""Tests for the Snort 3 converter and the signature tiers. Run: PYTHONPATH=src python tests/test_snort_to_eve.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from crossids.match_alerts import classify
from crossids.snort_to_eve import convert

EPOCH = int(pd.Timestamp("2017-07-05 12:00:00", tz="UTC").timestamp())


def snort_line(sec, sp, dp, gid, sid, msg, src="172.16.0.1", dst="192.168.10.50", proto="TCP",
               fstart=None, frac="250000"):
    ev = {"seconds": EPOCH + sec, "timestamp": f"07/05-12:00:{sec % 60:02d}.{frac}", "pkt_gen": "raw",
          "proto": proto, "src_addr": src, "dst_addr": dst, "gid": gid, "sid": sid, "rev": 1,
          "msg": f'"{msg}"', "class": "x", "priority": 2, "action": "allow"}
    if sp is not None:
        ev["src_port"], ev["dst_port"] = sp, dp
    if fstart is not None:
        ev["flowstart_time"] = EPOCH + fstart
    return json.dumps(ev)


def test_convert():
    e = convert(snort_line(3, 5000, 80, 1, 2024, "SERVER-WEBAPP test"))
    assert e["timestamp"] == "2017-07-05T12:00:03.250000+0000"
    assert e["alert"]["signature_id"] == 2024 and e["alert"]["signature"] == "SERVER-WEBAPP test"
    assert e["src_port"] == 5000 and e["dest_port"] == 80 and e["proto"] == "TCP" and "flow" not in e
    b = convert(snort_line(3, 5000, 80, 119, 7, "(http_inspect) something odd", fstart=1))
    assert b["alert"]["signature_id"] == 119 * 10_000_000 + 7
    assert b["flow"]["start"] == "2017-07-05T12:00:01.000000+0000"
    i = convert(snort_line(1, None, None, 1, 384, "PROTOCOL-ICMP PING", proto="ICMP"))
    assert "src_port" not in i and i["proto"] == "ICMP"


def test_classify():
    assert classify("(http_inspect) URI has percent-encoding") == "anomaly"
    assert classify("(decode) bad TCP checksum") == "noise"
    assert classify("(ipv4) IPv4 datagram length > captured length") == "noise"
    assert classify("(port_scan) TCP portscan") == "threat"
    assert classify("PROTOCOL-ICMP PING") == "info"
    assert classify("POLICY-OTHER something") == "info"
    assert classify("SERVER-WEBAPP SQL injection attempt") == "threat"
    assert classify("SURICATA TCPv4 invalid checksum") == "noise"
    assert classify("SURICATA HTTP Response excessive header repetition") == "anomaly"
    assert classify("ET INFO TLS Handshake Failure") == "info"
    assert classify("ET EXPLOIT Possible OpenSSL HeartBleed") == "threat"


def test_pipeline():
    """Snort lines -> converter -> matcher, including an alert attributed by engine flow start."""
    t0 = pd.Timestamp("2017-07-05 12:00:00")
    flows = pd.DataFrame([
        {"id": 1, "Src IP": "172.16.0.1", "Src Port": 5000, "Dst IP": "192.168.10.50", "Dst Port": 80,
         "Protocol": 6, "Timestamp": t0, "Flow Duration": 10_000_000, "Label": "Web Attack - SQL Injection"},
        {"id": 2, "Src IP": "172.16.0.1", "Src Port": 5001, "Dst IP": "192.168.10.50", "Dst Port": 80,
         "Protocol": 6, "Timestamp": t0 + pd.Timedelta(seconds=2), "Flow Duration": 5_000_000, "Label": "BENIGN"},
    ])
    lines = [
        snort_line(3, 5000, 80, 1, 2024, "SERVER-WEBAPP SQL injection attempt"),       # inside flow 1
        snort_line(50, 80, 5001, 119, 7, "(http_inspect) odd response", src="192.168.10.50",
                   dst="172.16.0.1", fstart=2),                                         # late, via flow start -> flow 2
        snort_line(9, 6000, 80, 1, 2024, "SERVER-WEBAPP SQL injection attempt"),       # no such flow
        "garbage",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        flows.to_parquet(tmp / "day.parquet", index=False)
        (tmp / "alert_json.txt").write_text("\n".join(lines) + "\n")
        env_run = [sys.executable, "-W", "ignore", "-m"]
        subprocess.run(env_run + ["crossids.snort_to_eve", "--snort", str(tmp / "alert_json.txt"),
                                  "--out", str(tmp / "alerts.jsonl")], check=True, capture_output=True)
        assert len((tmp / "alerts.jsonl").read_text().splitlines()) == 3
        subprocess.run(env_run + ["crossids.match_alerts", "--alerts", str(tmp / "alerts.jsonl"),
                                  "--flows", str(tmp / "day.parquet"), "--out", str(tmp / "out")],
                       check=True, capture_output=True)
        det = pd.read_parquet(tmp / "out" / "flow_detection.parquet").set_index("id")
        assert (bool(det.loc[1, "t1"]), bool(det.loc[1, "t2"])) == (True, True)
        assert (bool(det.loc[2, "t1"]), bool(det.loc[2, "t2"])) == (False, True)
        rule = pd.read_csv(tmp / "out" / "alert_matching_by_rule.csv").set_index("tier")
        assert int(rule.loc["anomaly", "engine_flow_start"]) == 1
        assert int(rule.loc["threat", "unmatched"]) == 1


def test_family_and_draft():
    from crossids.match_alerts import attack_family
    from crossids.draft_signature_map import propose
    assert attack_family("DoS Slowloris - Attempted") == "DoS"
    assert attack_family("Web Attack - XSS") == "Web Attack"
    assert attack_family("SSH-Patator") == "Brute Force"
    assert attack_family("Infiltration - Portscan") == "Portscan"
    assert attack_family("BENIGN") is None
    assert propose("ET EXPLOIT Possible OpenSSL HeartBleed Large HeartBeat Response")[0] == "Heartbleed"
    assert propose("ET WEB_SERVER Unusually Fast HTTP Requests With Referer Url Matching DoS Tool")[0] == "DoS;DDoS"
    assert propose("OS-LINUX Linux Kernel Challenge ACK provocation attempt")[0] == "none"
    assert propose("(port_scan) UDP filtered portsweep")[0] == "Portscan"
    assert propose("(port_scan) ICMP filtered sweep")[0] == "Portscan"
    assert propose("SQL generic sql exec injection attempt")[0] == "none"
    assert propose("SERVER-WEBAPP SQL injection attempt")[0] == "Web Attack"


if __name__ == "__main__":
    test_convert()
    test_classify()
    test_pipeline()
    test_family_and_draft()
    print("test_snort_to_eve passed")
