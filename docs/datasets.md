# Datasets

Checked 2026-11-27. Sizes are as reported by the sources; SHA-256 values are recorded
by the download scripts into `/data/crossids/logs/checksums.txt` on the server.

| Dataset | Item | Size | Source | Status |
|---|---|---|---|---|
| CIC-IDS2017 improved | `CICIDS2017_improved.zip` (flow CSV, corrected labels) | 328 MB | https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/ | Script ready (`10_download_corrected.sh`) |
| CSE-CIC-IDS2018 improved | `CSECICIDS2018_improved.zip` (flow CSV, corrected labels) | 9.7 GB | same page | Script ready |
| CIC-IDS2017 | PCAPs, 5 daily files | about 50 GB | Official page: https://www.unb.ca/cic/datasets/ids-2017.html | Downloading since 2026-11-27 11:23 (`11_download_cic2017_pcap.sh`); pcapng format |
| UNSW-NB15 | PCAPs | about 100 GB | Official page: https://research.unsw.edu.au/projects/unsw-nb15-dataset | Link to be obtained from the official page |
| UNSW-NB15 | Ground-truth and flow CSVs | under 1 GB | same page | Not started |

Notes:
- Unofficial mirrors of the CIC-IDS2017 PCAPs exist (e.g. on Hugging Face). Use the
  official source; if a mirror is ever used, verify against the official MD5 files.
- CIC also publishes "CIC-UNSW-NB15", CICFlowMeter features extracted from the
  UNSW-NB15 PCAPs: https://www.unb.ca/cic/datasets/cic-unsw-nb15.html (candidate for
  the common feature set).
- Citation: Liu et al. (CNS 2022) and Sharafaldin et al. (2018) for the CIC data;
  Moustafa and Slay (2015) for UNSW-NB15. Licence terms to be read on each page.

## Download sources and terms (checked 2026-11-27)

CIC-IDS2017
- Official page links to: http://cicresearch.ca/CICDataset/CIC-IDS-2017/ (opens a
  registration form: name, email, organisation, job title, country; to be filled in
  by the owner in a browser)
- Per-day capture sizes on the page: Mon 11.0 G, Tue 11 G, Wed 13 G, Thu 7.8 G, Fri 8.3 G.
- Terms: "publicly available for researchers"; no named licence. Cite Sharafaldin,
  Lashkari, Ghorbani (ICISSP 2018).

UNSW-NB15
- Official page links to a SharePoint folder holding pcap, BRO, Argus, CSV and reports.
- Terms: free use for academic research granted in perpetuity; commercial use must be
  agreed with the authors (Nour Moustafa, Jill Slay).
- Decision 2026-11-27 (owner): use is non-commercial research for a journal paper,
  so the authors are not being emailed. The dataset must not be used in any paid
  product or client service. State this use in the paper's data availability section.
- Required citations: five papers listed on the official page.

2026-11-27 10:59 - download of `CICIDS2017_improved.zip` in progress on the server
(139 MB of 328 MB at 2-3.5 MB/s).

## CIC-IDS2017 improved: structure (inspected 2026-11-27)

- Zip holds five CSVs: monday, tuesday, wednesday, thursday, friday; 1.15 GB unpacked.
- 91 columns: `id`, `Flow ID`, `Src IP`, `Src Port`, `Dst IP`, `Dst Port`, `Protocol`,
  `Timestamp` (microsecond precision), 81 CICFlowMeter features, `Label`,
  `Attempted Category`.
- The 5-tuple, `Timestamp` and `Flow Duration` (microseconds) are present, which is
  what alert-to-flow matching needs.
- To verify against the PCAPs: the time zone of `Timestamp` (first Friday row is
  11:59:50, consistent with UTC for a 09:00 local start, but not yet confirmed).
- Converted to Parquet by `src/crossids/prepare_cic2017.py`.

## CSE-CIC-IDS2018 improved: structure (checked 2026-11-27)

- Zip holds ten daily CSVs (Wednesday-14-02-2018 ... Friday-02-03-2018), 36.0 GB unpacked.
- Same 91 columns, same order, as CIC-IDS2017 improved (same corrected CICFlowMeter), so
  the two datasets share one feature set without any alignment step.
- Converted to Parquet by `src/crossids/prepare_cic2017.py` into
  /data/crossids/flows/cse2018_improved/.
