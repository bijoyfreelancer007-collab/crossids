"""Draft the signature -> attack-family map used for the on-target detection level (T1on).

Reads signature_tiers.csv and signatures_by_label.csv from one or more matched/ folders,
takes every threat-tier signature, proposes an attack family from keywords in its name,
and writes a CSV for human review. Rows already marked status=reviewed in an existing
map are kept unchanged; every other row is (re)drafted.

Families: DoS, DDoS, Heartbleed, Web Attack, Brute Force, Botnet, Infiltration, Portscan;
several are separated by ';'. 'none' = the signature does not name any of these attacks.

Usage:
    python -m crossids.draft_signature_map --matched suricata=.../matched \
        --matched snort3=.../matched --out configs/signature_attack_map.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

# (pattern, family, reason); first match wins. Deliberately conservative.
RULES = [
    (r"heartbleed|heartbeat", "Heartbleed", "names Heartbleed / TLS heartbeat"),
    (r"\bddos\b", "DDoS", "names DDoS"),
    (r"\bdos\b|denial of service|slowloris|slow ?http|r-u-dead-yet|\bflood\b", "DoS;DDoS",
     "names a denial-of-service tool or flood"),
    (r"port ?scan|port ?sweep|\bsweep\b|\bnmap\b|\bmasscan\b|\bscan\b", "Portscan", "names a scan or sweep"),
    (r"sql injection|\bsqli\b|union select", "Web Attack", "names SQL injection"),
    (r"\bxss\b|cross[- ]site scripting", "Web Attack", "names cross-site scripting"),
    (r"brute ?force|password guess|login attempt|failed login|auth(entication)? fail",
     "Brute Force;Web Attack", "names password guessing"),
    (r"\bcnc\b|\bc2\b|command and control|botnet|\bares\b", "Botnet", "names botnet / C2"),
]
FAMILIES = {"DoS", "DDoS", "Heartbleed", "Web Attack", "Brute Force", "Botnet", "Infiltration",
            "Portscan", "none"}
COLUMNS = ["engine", "sid", "signature", "family", "status", "rationale", "seen_on",
           "benign_flows", "reviewer", "review_note"]


def propose(signature: str) -> tuple[str, str]:
    low = signature.lower()
    for pat, fam, why in RULES:
        if re.search(pat, low):
            return fam, f"keyword: {why}"
    return "none", "no attack keyword in the signature name"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--matched", action="append", required=True, help="engine=path/to/matched")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    tiers_all, lab_all = [], []
    for spec in args.matched:
        engine, path = spec.split("=", 1)
        path = Path(path)
        tiers_all.append(pd.read_csv(path / "signature_tiers.csv").assign(engine=engine))
        lab_all.append(pd.read_csv(path / "signatures_by_label.csv").assign(engine=engine))
    tiers = pd.concat(tiers_all).drop_duplicates(["engine", "sid"])
    by_lab = (pd.concat(lab_all).groupby(["engine", "sid", "Label"], as_index=False)["flows"].sum())
    rows = []
    for r in tiers[tiers["tier"] == "threat"].itertuples():
        seen = by_lab[(by_lab["engine"] == r.engine) & (by_lab["sid"] == r.sid)]
        atk = seen[seen["Label"] != "BENIGN"].sort_values("flows", ascending=False)
        seen_on = "; ".join(f"{l} ({n})" for l, n in zip(atk["Label"], atk["flows"])) or "-"
        benign = int(seen.loc[seen["Label"] == "BENIGN", "flows"].sum())
        fam, why = propose(str(r.signature))
        rows.append({"engine": r.engine, "sid": int(r.sid), "signature": r.signature,
                     "family": fam, "status": "draft", "rationale": why, "seen_on": seen_on,
                     "benign_flows": benign, "reviewer": "", "review_note": ""})
    new = pd.DataFrame(rows, columns=COLUMNS)

    if args.out.exists():
        old = pd.read_csv(args.out, dtype=str).fillna("")
        kept = old[old["status"] == "reviewed"]
        bad = set(f for v in kept["family"] for f in v.split(";")) - FAMILIES
        if bad:
            raise SystemExit(f"Unknown families in reviewed rows: {sorted(bad)}")
        key = set(zip(kept["engine"], kept["sid"].astype(int)))
        new = new[[(e, s) not in key for e, s in zip(new["engine"], new["sid"])]]
        new = pd.concat([kept.assign(sid=kept["sid"].astype(int)), new], ignore_index=True)
    new = new.drop_duplicates(["engine", "sid"]).sort_values(["engine", "status", "family", "sid"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(args.out, index=False)
    print(f"Signature map: {len(new)} threat signatures "
          f"({int((new['status'] == 'reviewed').sum())} reviewed, "
          f"{int((new['status'] == 'draft').sum())} draft) -> {args.out}")
    show = new[new["seen_on"] != "-"][["engine", "sid", "family", "status", "signature", "seen_on"]]
    print("\nThreat signatures that fired on attack flows:")
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(show.to_string(index=False))


if __name__ == "__main__":
    main()
