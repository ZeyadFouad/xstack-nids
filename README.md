# X-STACK NIDS

**An explainable stacking ensemble that keeps a network intrusion detector accurate as attacks change.**

Most intrusion detectors are trained once and slowly go stale: attackers change their tools, normal traffic shifts, and accuracy drops without anyone noticing (concept drift). They also block traffic without saying why.

X-STACK NIDS combines three gradient-boosting models (XGBoost, LightGBM, CatBoost) under a stacking meta-learner, explains every decision with SHAP, and watches those explanations over time. When the traffic, or the reasons behind the model's decisions, start to shift, it retrains before accuracy falls.

📄 **Research paper:** [X-STACK NIDS — proposal, literature review & methodology](https://zeyadfouad.vercel.app/media/X-STACK_NIDS_Research.pdf)

## Status

| Phase | What it does | Status |
|---|---|---|
| 1. Drift evidence | Build a time-ordered, multi-network NetFlow stream and prove drift exists before training anything | ✅ Done |
| 2. Base learners | Train XGBoost, LightGBM and CatBoost on the warm-up window | ⏳ Next |
| 3. Stacking | Meta-learner that combines the three models | Planned |
| 4. SHAP monitor | Per-alert reason codes + drift detection on SHAP values | Planned |
| 5. Feedback loop | Automatic recalibration when drift is detected | Planned |

## Phase 1: building the stream

`phase1_build_stream.py` joins four NetFlow v3 datasets in the order they were collected, so each one acts as a new "network era":

`UNSW-NB15 → BoT-IoT → CSE-CIC-IDS2018 → ToN-IoT`

It then:

- keeps the 53 shared NetFlow features and drops IPs, ports and timestamps, so models learn traffic behaviour instead of memorising "this IP is an attacker"
- maps each dataset's attack labels into shared families (DoS, DDoS, Recon, Web attack, Brute force, Malware, Exploit)
- holds back the first 20% of the first network as warm-up training data
- splits the rest into windows of 50,000 flows and measures drift in each with the Population Stability Index (PSI > 0.25 = major shift)

**Outputs** (in `data/processed/`):

- `stream.parquet`: the cleaned, time-ordered stream
- `window_stats.csv`: attack rate, PSI drift and class mix per window
- `drift_report.png`: a 3-panel chart showing the drift
- `meta.json`: features, segment sizes and settings

## Run it

1. Download the NetFlow v3 versions of the four datasets (from the University of Queensland NIDS datasets page) and put the CSV or Parquet files in `data/raw/`.
2. Install and run:

```bash
pip install polars pyarrow numpy pandas matplotlib
python phase1_build_stream.py
```

## Author

**Zeyad Fouad**, BSc Computer Science (AI), Asia Pacific University, Kuala Lumpur
[Portfolio](https://zeyadfouad.vercel.app) · [LinkedIn](https://www.linkedin.com/in/zeyadfouad/) · Supervisor: Dr. Maria Selvi Puspa Dass
