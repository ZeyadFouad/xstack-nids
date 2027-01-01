# X-STACK NIDS

**An intrusion detector that notices when its network changes, explains what changed, and repairs itself, without needing labels to raise the alarm.**

Trained on one network (UNSW-NB15), a stacking ensemble scores F1 **0.998**. Moved to a different network (ToN-IoT), the same model drops to **0.002**: it misses 99.9% of attacks. X-STACK detects the change within **2,000 flows** using label-free detectors, uses SHAP to show *why* the model failed, and adapts its way back to F1 **0.80**. A federated version lets both organisations train one detector together, reaching **99.5%** of a centralised model without a single flow leaving either organisation.

**Live demo:** [xstack-nids.streamlit.app](https://xstack-nids-c3mzudzdz6rypyhlcgmte2.streamlit.app) (press *Tell the story*)  
**Research paper:** [X-STACK NIDS: proposal, literature review and methodology](https://zeyadfouad.dev/media/X-STACK_NIDS_Research.pdf)

![Dashboard: two-channel chart recorder of drift and F1](docs/dashboard.png)

---

## Results

### 1. Drift is real, and it is measurable
Four NetFlow v3 datasets share the same 53 features and real timestamps, so different networks can be compared honestly. I used two: UNSW-NB15 (enterprise-style traffic) followed by ToN-IoT (IoT traffic), about 2 million flows and 46 usable features. IPs and ports were removed so the model cannot memorise attackers.

| Network | Mean PSI vs training data |
|---|---|
| UNSW-NB15 (home) | 0.018 |
| ToN-IoT (new) | **4.061** (about 225× more drift) |

PSI separated the two networks perfectly: all 21 ToN-IoT windows crossed the 0.25 alert line and none of the UNSW windows did. The features that drifted most were all about packet size (`MIN_IP_PKT_LEN`, `SHORTEST_FLOW_PKT`, `NUM_PKTS_UP_TO_128_BYTES`), as expected when IoT devices with many tiny packets replace enterprise hosts.

Drift also appears *without attacks*: the first ToN-IoT windows have an attack rate near 0% but PSI about 6. This is covariate drift, which a detector that only watches errors cannot see.

![Phase 1 drift evidence](docs/phase1_drift.png)

### 2. A static model collapses
A stacking ensemble (XGBoost, LightGBM and CatBoost, combined by a logistic meta-learner trained on out-of-fold predictions) was trained once on 199,909 UNSW flows (3.7% attacks) and never updated.

| | F1 | Precision | Recall | AUC | False-positive rate |
|---|---|---|---|---|---|
| UNSW-NB15 (home) | 0.998 | 0.996 | 1.000 | 1.000 | 0.000 |
| ToN-IoT (new) | **0.002** | 0.225 | 0.001 | 0.702 | 0.002 |
| ToN-IoT, same ensemble trained on ToN-IoT data | **0.931** | | | | |

- **Drift is the cause, not task difficulty.** The identical ensemble reaches 0.931 once it sees data from the new network.
- **Drift predicts failure.** Spearman ρ between per-window PSI and F1 is −0.74.
- **Stacking can be less robust than its best member.** On ToN-IoT, CatBoost alone scored about 0.60, but the meta-learner had given it the lowest weight (0.26) on UNSW, so the stack ignored the one model that still worked.
- AUC stays at 0.70, so some ranking signal survives; the decision boundary no longer fits. Moving the threshold alone will not fix it.

![Phase 2 static baseline](docs/phase2_static.png)

### 3. Label-free detectors catch the change first
Six detectors ran on the same stream in batches of 2,000 flows. All label-free thresholds were calibrated on held-out home-network data only (mean + 3σ); nothing from the new network was used for tuning. A persistence rule (3 drifted batches in a row) was applied equally to all of them.

| Detector | Needs labels | Delay after the change | False alarms on UNSW |
|---|---|---|---|
| ADWIN (error rate) | yes | 286,000 flows | 0 |
| Page-Hinkley (error rate) | yes | 6,000 | 0 |
| PSI (features) | no | 2,000 | 4 |
| KS distance (features) | no | 2,000 | 2 |
| Pred-PSI (model output) | no | 6,000 | 0 |
| **SHAP-drift (model reasoning)** | no | **2,000** | 7 |

- **ADWIN was 286,000 flows late.** Early ToN-IoT traffic has almost no attacks, so the error rate stayed low while the traffic had completely changed.
- **KS with p-values missed everything.** At thousands of flows per test it rejects almost every feature even inside the home network, so its calibrated threshold (1.05) sat above its maximum possible score. Switching to the KS *distance* (an effect size) fixed it. This is a known weakness of significance tests on large samples.
- The persistence rule cut false alarms by about 70–90% (SHAP 24 → 7, KS 25 → 2, PSI 22 → 4) for one extra batch of delay. Most of the remaining alarms fall in an attack-free stretch of UNSW, so some are probably real, smaller shifts rather than pure noise.
- **SHAP explains the failure.** The largest change in the model's attention is `MAX_TTL` (−0.232 share). On UNSW the model leaned heavily on TTL, a feature that research has flagged as a testbed artifact of UNSW-NB15. No other detector can say *why*.

![Phase 3 detector comparison](docs/phase3_detectors.png)

### 4. Detect, adapt, recover
Each strategy replays the stream test-then-train: it predicts a batch before seeing its labels, and labels arrive **10,000 flows late**, as they would from a human analyst. Adaptation is triggered by a hybrid monitor: the fast label-free vote (2 of 3: KS, Pred-PSI, SHAP-drift), plus Page-Hinkley on the delayed labels, plus an F1 guard (below 0.6) for a model that stays steadily wrong.

| Strategy | F1 on ToN-IoT | Adaptations | Total adaptation time |
|---|---|---|---|
| Static (never adapts) | 0.00 | 0 | 0 |
| Periodic (every 50 batches, no detector) | 0.77 | 15 | ~3,000 s |
| Full retrain | **0.81** | 11 | ~200 s |
| Sliding window (40,000 flows) | 0.79 | 10 | ~100 s |
| **Incremental** (add trees) | **0.80** | 10 | **~15 s** |
| Reweight (meta-learner only) | 0.70 | 11 | ~2 s |

- **Incremental gives the best trade-off:** 99% of Full's accuracy at about 1/15 of the cost. Its meta-learner moved almost all of its weight onto CatBoost by itself, matching the Phase 2 finding.
- **The detector pays for itself.** Periodic retrained more often, cost about 200× more than Incremental, and still scored lower.
- **Reweight alone** recovers 0 → 0.70 in about 2 seconds, but its weights swing between adaptations. It works as a fast first response, not as a cure.
- **Recurring drift:** a new attack type near the end of the stream crashes every model, and the adaptive ones recover within about 10–20 batches.

**TTL shortcut test.** Retraining the static model without the TTL features keeps home F1 at 1.00 and lifts ToN-IoT from 0.00 to 0.16. TTL is a shortcut, but it explains only part of the collapse; most of it is genuine drift.

![Phase 4 adaptation](docs/phase4_adaptation.png)

### 5. Organisations learn together without sharing traffic
Each network is treated as a separate organisation whose traffic cannot leave the building. FedAvg and FedProx are implemented from scratch in PyTorch; even feature scaling uses federated statistics (only counts, sums and sums of squares are shared). Differential privacy uses DP-SGD (Opacus, δ = 10⁻⁵).

| Setting | F1 UNSW | F1 ToN-IoT | Mean F1 | Membership-attack AUC |
|---|---|---|---|---|
| Local, UNSW only | 0.998 | 0.330 | 0.664 | 0.500 |
| Local, ToN-IoT only | 0.076 | 0.921 | 0.499 | 0.504 |
| Centralised (pooled, not private) | 0.997 | 0.905 | 0.951 | 0.501 |
| **FedAvg** | 0.996 | 0.895 | **0.946** | 0.499 |
| **FedProx** | 0.996 | 0.911 | **0.954** | 0.499 |
| FedAvg + DP, ε = 8 | 0.991 | 0.895 | 0.943 | 0.496 |
| FedAvg + DP, ε = 4 | 0.991 | 0.890 | 0.941 | 0.496 |
| FedAvg + DP, ε = 1 | 0.990 | 0.884 | 0.937 | 0.496 |
| Overfitted control | 0.931 | 0.887 | 0.909 | 0.527 |

- **Federation fixes the cross-network problem.** Alone, each organisation's model fails on the other network; trained together, one model works on both.
- **FedAvg reaches 99.5% of centralised performance.** FedProx converges faster (about 0.85 mean F1 by round 2, against 0.70 for FedAvg) and finishes level with centralised. With a single run, treat the two as equal.
- **Strong differential privacy is nearly free.** ε = 1 costs 0.009 F1.
- **The attack found almost nothing, and that result needs care.** Every model sits at about 0.50. The overfitted control reached only 0.527, which shows the loss-threshold attack works but is weak. DP's value here is its mathematical guarantee rather than a measured difference; a stronger attack (LiRA with shadow models) is future work.

![Phase 5 federated learning and privacy](docs/phase5_federated.png)

---

## Limitations
- **Two networks, one lab.** UNSW-NB15 and ToN-IoT both come from the UNSW Canberra Cyber Range. A network from a different organisation (CSE-CIC-IDS2018) would be stronger evidence of generalisation.
- **Single runs.** No seeds were repeated, so small differences (FedProx vs centralised, Full vs Incremental) are within noise.
- **Label-limited recovery.** Between batches 400 and 600 every adaptive strategy stays near 0, because early ToN-IoT traffic has few attacks and labels arrive late. Recovery there is limited by the labels, not the method.
- **Different detectors in different phases.** Phases 2–4 use gradient-boosted trees; Phase 5 uses an MLP so that DP-SGD applies. The MLP's 0.911 on ToN-IoT is close to the ensemble's 0.931 reference, but the two are not the same model.
- The TTL test also dropped `DNS_TTL_ANSWER`, a DNS setting rather than the packet TTL, which makes it slightly stricter than intended.

## Run it yourself
Requires Python 3.12 (tested on Ubuntu under WSL2). Each phase reads the previous phase's outputs from `data/processed/`.

```bash
git clone https://github.com/ZeyadFouad/xstack-nids.git && cd xstack-nids
python3 -m venv .venv && source .venv/bin/activate
pip install polars pyarrow numpy pandas matplotlib xgboost lightgbm catboost scikit-learn scipy joblib river streamlit plotly
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install opacus
```

Download **NF-UNSW-NB15-v3** and **NF-ToN-IoT-v3** from the [University of Queensland NIDS datasets page](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) and unzip them anywhere inside `data/raw/`. Then:

| Step | Command | Time on a laptop CPU |
|---|---|---|
| 1. Stream and drift evidence | `python phase1_build_stream.py` | < 1 min |
| 2. Static stacking ensemble | `python phase2_static_baseline.py` | ~8 min |
| 3. Drift detectors | `python phase3_drift_detectors.py` | ~2 min |
| 4. Adaptation strategies | `python phase4_adaptation.py` | ~70 min |
| 5. Federated learning and privacy | `python phase5_federated_privacy.py` | ~16 min |
| Dashboard | `streamlit run dashboard.py` | opens at http://localhost:8501 |

The public dashboard reads the small copies of the results in `results/`; the raw datasets are not in this repository.

## Built with
Polars, XGBoost, LightGBM, CatBoost, scikit-learn, SHAP (native TreeSHAP in XGBoost), River, PyTorch, Opacus, Streamlit, Plotly.

## References
- Luay, Layeghy, Hosseininoorbin, Sarhan, Moustafa, Portmann. *Temporal Analysis of NetFlow Datasets for Network Intrusion Detection Systems.* arXiv:2503.04404, 2025 (the NetFlow v3 datasets).
- Bifet and Gavaldà. *Learning from Time-Changing Data with Adaptive Windowing* (ADWIN). SDM 2007.
- Page. *Continuous Inspection Schemes* (Page-Hinkley). Biometrika, 1954.
- Lundberg and Lee. *A Unified Approach to Interpreting Model Predictions* (SHAP). NeurIPS 2017.
- McMahan et al. *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg). AISTATS 2017.
- Li et al. *Federated Optimization in Heterogeneous Networks* (FedProx). MLSys 2020.
- Abadi et al. *Deep Learning with Differential Privacy* (DP-SGD). CCS 2016.
- Yeom et al. *Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting* (loss-threshold membership inference). CSF 2018.

## Author
Zeyad Fouad, BSc Computer Science (AI), Asia Pacific University, Kuala Lumpur.
[GitHub](https://github.com/ZeyadFouad) · [LinkedIn](https://linkedin.com/in/zeyadfouad) · zeyaadfouad@gmail.com
