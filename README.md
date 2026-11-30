# CrossIDS

Cross-dataset evaluation of machine-learning and signature-based intrusion detection on
corrected public benchmark traffic.

An IDS model trained on one public dataset usually scores almost perfectly on held-out
flows of that same dataset. CrossIDS measures how much of that survives on traffic from a
*different* dataset, why it fails, what simple fixes recover, and how the open-ruleset
signature engines Suricata and Snort 3 compare on the same traffic.

## Main results

| Setting | MCC (three tree ensembles) |
|---|---|
| Within CIC-IDS2017 / CSE-CIC-IDS2018 (connection-disjoint split, natural prevalence, 5 seeds) | 0.9990-0.9998 |
| Train CSE-CIC-IDS2018, test CIC-IDS2017 (10 seeds) | 0.49-0.61 |
| Train CIC-IDS2017, test CSE-CIC-IDS2018 (10 seeds) | 0.11-0.22 |
| Into or out of CIC-UNSW-NB15 | at most 0.24 |
| Source + 1,000 random target labels | about 0.98 |
| Source + 1,000 labels from earlier target days | 0.18-0.52 lower than random labels |

Threshold-free metrics separate the two CIC directions: 2018 -> 2017 is mainly
miscalibration (ROC-AUC 0.98), whereas in 2017 -> 2018 the two dominant attack classes are
ranked below benign traffic. Label-free corrections (KS selection, alignment, importance
weighting, BBSE, self-training) do not help; class-matched label draws show that the
loss from earlier-day labels is missing attack classes, not drift.

## What is in this repository

| Path | Contents |
|---|---|
| `src/crossids/` | Python package: data preparation, training, cross-dataset evaluation, shift analysis, mitigation, alert-to-flow matching |
| `scripts/server/` | Numbered shell scripts, one per pipeline step, run in order on an Ubuntu server |
| `tests/` | Self-contained tests on synthetic data (`bash tests/run_all.sh`) |
| `configs/` | Signature-to-attack-family map used for the on-target detection level |
| `docs/` | Design, dataset notes, experiment log, reproduction guide |
| `results/` | Tables and figures that appear in the paper |

Raw datasets, PCAPs, Parquet files and models are **not** included (see Data).

## Pipeline

| Step | Script | Module | Output |
|---|---|---|---|
| Setup | `00`-`04`, `99` | - | Python env, Suricata 8, Snort 3, Zeek; versions in `docs/tool-versions.txt` |
| Data | `10`, `11`, `40` | `prepare_cic2017` | Improved CIC flows as Parquet; CIC-IDS2017 PCAPs |
| Within-dataset baseline | `20` | `baseline` | Table: within-dataset MCC |
| Signature engines | `30`-`36` | `match_alerts`, `snort_to_eve`, `alerts_summary` | Engine vs ML detection per attack class, time to first alert |
| Cross-dataset ML | `41` | `crossds` | Table: cross-dataset MCC, per-label rates |
| Dataset shift | `42` | `shift` | KS per feature, domain-classifier AUC |
| Mitigation | `43` | `mitigate` | MCC gain of each fix over the all-feature model |
| Robustness | `44` | `robust` | 10 seeds, threshold re-tuning, label budgets, target-only, time-ordered labels |
| Shift corrections | `45` | `adapt` | KS selection, z-score, importance weighting, BBSE |
| 77-feature control | `46` | `robust --features-like` | CIC pair on the features shared with CIC-UNSW-NB15 |
| Signature map review | `47` | `draft_signature_map`, `match_alerts` | Reviewed signature-to-family map, engine re-match |
| Follow-up controls | `48` | `within`, `followup` | Within-dataset re-score, several temporal cuts with class-matched labels, self-training |
| Third dataset | `50` | `prepare_cic_unsw` | CIC-UNSW-NB15 within and cross |

See [`docs/REPRODUCE.md`](docs/REPRODUCE.md) for exact commands, run times and which
output file feeds which table or figure.

## Quick start

```bash
git clone <this repository> ~/crossids && cd ~/crossids
python3 -m venv ~/crossids-venv && ~/crossids-venv/bin/pip install -r requirements.txt
bash tests/run_all.sh                        # all tests, synthetic data, 1-2 min
```

Every long step is a detached shell script that writes a log to `/data/crossids/logs/`:

```bash
bash scripts/server/41_cross_cic.sh          # start
tail -n 5 /data/crossids/logs/cross_cic.log  # progress
```

## Hardware used

One virtual machine: 6 vCPU (Intel Core i7-8700), 13 GiB RAM, no GPU, Ubuntu 26.04.
All code streams Parquet in batches so that it fits in this memory.

## Data

Only public datasets are used, and only offline (replayed captures, never a live network).
Download them from the official sources and cite them as they require:

| Dataset | Source | Citation |
|---|---|---|
| CIC-IDS2017 and CSE-CIC-IDS2018, improved labels | https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/ | Liu, Engelen, Lynar, Essam, Joosen (CNS 2022); Engelen, Rimmer, Joosen (2021) |
| CIC-IDS2017 PCAPs | https://www.unb.ca/cic/datasets/ids-2017.html | Sharafaldin, Lashkari, Ghorbani (ICISSP 2018) |
| CSE-CIC-IDS2018 | https://www.unb.ca/cic/datasets/ids-2018.html | Sharafaldin, Lashkari, Ghorbani (ICISSP 2018) |
| CIC-UNSW-NB15 | https://www.unb.ca/cic/datasets/cic-unsw-nb15.html | Mohammadian, Lashkari, Ghorbani (PST 2024); Moustafa, Slay (MilCIS 2015) |

The datasets keep their own terms; this repository's licence covers only the code and
the derived tables and figures.

## Licence

Code: MIT (see `LICENSE`). Tables and figures in `results/`: CC BY 4.0.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).
