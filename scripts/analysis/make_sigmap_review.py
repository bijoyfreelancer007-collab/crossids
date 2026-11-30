"""Build the signature-map review sheet (proposal per draft row) and a ready reviewed map."""
import os, sys
import pandas as pd
src, outdir = sys.argv[1], sys.argv[2]
m = pd.read_csv(src, dtype=str).fillna("")
P = {
"634":("Portscan","INDICATOR-SCAN rule; never fired on attack flows"),
"491":("Brute Force","FTP bad login = password guessing; fired on 3,972 FTP-Patator flows (draft said none)"),
"648":("none","shellcode pattern; no CIC attack uses shellcode; only benign hits"),
"649":("none","shellcode pattern; only benign hits"),"650":("none","shellcode pattern; only benign hit"),
"1390":("none","shellcode NOOP pattern; only benign hits"),"1394":("none","shellcode NOOP pattern; only benign hits"),
"1292":("Infiltration","post-compromise directory listing; fired only on Infiltration flows (draft said none)"),
"46983":("Infiltration","cmd.exe banner = remote shell after compromise; fired only on Infiltration (draft said none)"),
"1325":("none","names an SSH CRC32 exploit, not brute force; incidental hits on SSH-Patator"),
"1418":("none","plain SNMP request; names no attack although the hits are scan traffic"),
"1421":("none","plain SNMP AgentX request; names no attack"),
"1675":("none","Oracle login parsing; only benign hits"),
"2179":("none","names an FTP format-string exploit, not brute force"),
"2417":("none","names an FTP format-string exploit, not brute force"),
"23621":("none","packer/obfuscation; only benign hits"),
"2019348":("DDoS","names a DDoS tool; fired on 20 DDoS flows"),
"2023205":("Infiltration","'DOS prompt' = Windows command shell, NOT denial of service (keyword false match); fired on Infiltration"),
"2023207":("Infiltration","'DOS prompt' = Windows command shell, NOT denial of service (keyword false match); fired on Infiltration"),
"2001219":("Brute Force;Portscan","threshold rule on many SSH connections; mostly SSH-Patator hits"),
"2001581":("Portscan","ET SCAN behavioural rule"),"2001972":("Portscan","ET SCAN behavioural rule"),
"2002383":("Brute Force","names FTP brute force; 2,952 FTP-Patator hits (draft said Portscan because of 'SCAN')"),
"2002910":("Portscan","VNC port scan"),
"2002992":("Portscan;Brute Force","ET SCAN rapid-connection rule; hits are port-scan traffic"),
"2002993":("Portscan;Brute Force","ET SCAN rapid-connection rule; hits are port-scan traffic"),
"2002994":("Portscan;Brute Force","ET SCAN rapid-connection rule; hits are port-scan traffic"),
"2002995":("Portscan;Brute Force","ET SCAN rapid-connection rule; hits are port-scan traffic"),
"2010935":("Portscan","inbound probe to DB port"),"2010936":("Portscan","inbound probe to DB port"),
"2010937":("Portscan","inbound probe to DB port"),"2010939":("Portscan","inbound probe to DB port"),
"2024364":("Portscan","Nmap user agent"),
"2009714":("Web Attack","names XSS; fired on all 18 XSS flows"),
"2010963":("Web Attack","names SQL injection"),"2017808":("Web Attack","names SQL injection"),
"2016672":("Web Attack","SQL error in the server response to an injection; fired only on SQL-injection flows (draft said none)"),
"2023638":("none","phishing redirect; only benign hits"),
"2034945":("Infiltration","reverse shell = post-compromise; fired only on Infiltration (draft said none)"),
"2102123":("Infiltration","cmd.exe banner; fired only on Infiltration (draft said none)"),
"2400066":("none","IP reputation list; only benign hits"),"2403399":("none","IP reputation list; only benign hits"),
}
for s in ["1220000003","1220000007","1220000017","1220000019","1220000021","1220000023","1220000024","1220000026"]:
    P[s] = ("Portscan", "Snort port_scan inspector")
d = m.status == "draft"
miss = set(m[d].sid) - set(P); assert not miss, miss
m["proposed_family"] = [P[s][0] if st == "draft" else f for s, st, f in zip(m.sid, m.status, m.family)]
m["proposal_note"] = [P[s][1] if st == "draft" else "already reviewed 27 Nov" for s, st in zip(m.sid, m.status)]
m["changed"] = ["yes" if (st == "draft" and pf != f) else "" for st, pf, f in zip(m.status, m.proposed_family, m.family)]
m["your_decision"] = ["approve" if st == "draft" else "" for st in m.status]
cols = ["engine","sid","signature","seen_on","benign_flows","family","proposed_family","changed","proposal_note",
        "your_decision","status","rationale","reviewer","review_note"]
out = m[cols].rename(columns={"family": "draft_family"}).sort_values(["status","changed","engine"], ascending=[True, False, True])
os.makedirs(outdir, exist_ok=True)
with pd.ExcelWriter(f"{outdir}/signature_map_review.xlsx", engine="openpyxl") as w:
    out.to_excel(w, index=False, sheet_name="review")
    ws = w.sheets["review"]
    for i, wd in enumerate([9,11,60,45,8,14,20,8,75,12,9,30,18,40]):
        ws.column_dimensions[chr(65 + i)].width = wd
    ws.freeze_panes = "D2"; ws.auto_filter.ref = ws.dimensions
r = m.copy()
r.loc[d, "family"] = r.loc[d, "proposed_family"]
r.loc[d, "reviewer"] = "Bijoy K. Chowdhury"
r.loc[d, "review_note"] = "approved 2026-11-29 (all-day review sheet)"
r.loc[d, "status"] = "reviewed"
r[["engine","sid","signature","family","status","rationale","seen_on","benign_flows","reviewer","review_note"]] \
    .to_csv(f"{outdir}/signature_attack_map.csv", index=False)
print(int(d.sum()), "draft rows;", int((m.changed == "yes").sum()), "changed by the proposal")
