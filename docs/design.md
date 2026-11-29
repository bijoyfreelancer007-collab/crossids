# Research design

Decided 2026-11-27. Owner delegated the choice; angle A selected as the core, with B
as an optional extension if time allows.

## Working title

Do signature-based engines generalise better than learned detectors? A flow-level,
cross-dataset comparison of Suricata, Snort 3 and machine-learning IDS on corrected
benchmark traffic.

## Research questions

- RQ1. On identical traffic, how does the per-attack-class detection of signature
  engines with open rulesets compare with ML models trained on a different dataset?
- RQ2. Which attack classes are caught by signatures but missed by cross-trained ML,
  and the reverse?
- RQ3. How much does the ruleset date, relative to the traffic date, change the
  signature results?
- RQ4 (optional, angle B). Does the cross-dataset gap of ML models change with the
  flow exporter used?

## Datasets

| Dataset | Use | Source of labels | PCAP needed |
|---|---|---|---|
| CIC-IDS2017 | ML + signature | Improved release (Liu et al., CNS 2022) | Yes, about 50 GB |
| UNSW-NB15 | ML + signature | Official ground-truth CSVs | Yes, about 100 GB |
| CSE-CIC-IDS2018 | ML only | Improved release (Liu et al., CNS 2022) | No (too large) |

## Method outline

1. Signature runs: `suricata -r` and `snort -r` on every PCAP, alerts written as JSON.
2. Alert-to-flow matching: join alerts to labelled flows on the 5-tuple and time
   window; a flow counts as detected if at least one alert maps to it.
3. Common ML feature set: features extracted from the PCAPs with one exporter for all
   datasets, so that columns mean the same thing everywhere.
4. ML models: random forest, XGBoost, LightGBM; within-dataset and every train/test pair.
5. Metrics: per-class recall and false-positive rate, MCC, macro-F1. No accuracy-only
   reporting, because of class imbalance.
6. Ruleset-date experiment: rerun signatures with an older ruleset snapshot.

## Alert-to-flow matching rule (match_alerts.py, v3)

Same endpoints (either direction) and protocol are required. Then: (1) alert time inside
the flow lifetime, tolerance only after the flow end; (2) alerts that Suricata raises at
flow timeout (EVE pkt_src "stream (flow timeout)") are matched through the engine's own
flow start time, because their timestamp is minutes later than the traffic; (3) alerts
up to the tolerance before a flow start. Default tolerance 1 s; results checked at 0, 5
and 60 s. Rule (2) changes the Slowhttptest results by two orders of magnitude, so it
must be described in the paper.

## Signature engine configuration

- Engines run offline on the capture files (`suricata -r`, `snort -r`), never on a live
  network.
- HOME_NET is set per dataset to that dataset's victim network (CIC-IDS2017:
  192.168.10.0/24). With the default HOME_NET (all private ranges) the attacker address
  172.16.0.1 counts as internal and rules of the form EXTERNAL_NET -> HOME_NET cannot
  fire. This choice must be reported, and a run with the default HOME_NET kept as a
  sensitivity check.
- Checksum validation is disabled (`-k none`), as usual for captured traffic.
- Ruleset: ET Open as fetched by suricata-update on 2026-11-27; the file date and rule
  count are written to each run's log.
- Snort 3: Talos Community ruleset (free, no registration), downloaded once with its
  SHA-256 and date; rules Talos ships disabled stay disabled; built-in decoder and
  inspector rules enabled. HOME_NET set in a private copy of the installed snort.lua so
  that derived variables (HTTP_SERVERS etc.) follow, as in suricata.yaml.
- Confound: each engine runs its own free ruleset, so engine and ruleset effects are
  mixed. To separate them later: Talos Registered rules on Snort 3 (needs a free
  snort.org account), or one ruleset on both engines.

## What counts as "detected" by a signature engine

The first run (CIC-IDS2017 Wednesday) showed that over 99.9% of alerts are engine
events, mostly checksum events caused by the capture itself. Detection is therefore
reported at three levels, for every attack class and for benign flows:

- T1, threat signatures only: rules that name an attack, exploit, scan or malware.
- T2, T1 plus protocol-anomaly engine events (HTTP, TLS, stream anomalies), excluding
  checksum and ethertype events.
- T3, any alert at all (reported only to show why it is not a usable criterion).

Unit of counting. Each level is reported at three granularities, because signature
rules typically alert once per connection or per threshold window while flow datasets
split one connection into many flows:

- per flow (the unit used by ML-IDS papers);
- per connection (all flows sharing endpoints and protocol within one attack label);
- per attack episode (label and time window): was any alert raised while it ran?

The mapping of each signature id to a level is kept in a versioned file so that the
classification is reproducible and open to review.

## Threats to validity to address in the paper

- Signature engines see payloads; flow-based ML does not. State this openly as a
  difference in information, not hide it.
- Open rulesets are not tuned to these networks; false-positive counts depend on that.
- Synthetic datasets carry design artefacts (Flood et al., 2024).
- Label corrections exist for the CIC datasets but not in the same form for UNSW-NB15.

## Reproducibility

Every table in the paper is produced by a script in this repository from the files
listed in `docs/datasets.md`, with tool versions from `docs/server.md`.
