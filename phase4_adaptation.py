"""
X-STACK NIDS - Phase 4: Self-healing. Detect drift -> get labels -> adapt -> compare.

Each strategy replays the SAME stream, batch by batch ("test, then train"):
  1. predict the batch (this is what gets scored - the model never sees labels first)
  2. update its drift monitor - HYBRID trigger:
       fast   label-free 2-of-3 vote (KS + Pred-PSI + SHAP-drift, persistence rule)
       safety Page-Hinkley on the error rate, fed as the delayed labels arrive
       guard  F1 on the delayed labels since the last adaptation < GUARD_F1
              (catches a model that is steadily wrong - no change for PH to see)
  3. labels only become available LABEL_DELAY batches later (an analyst is slower
     than the traffic); once enough post-alarm labels exist, adapt.

Strategies
  Static        never adapts (Phase 2 model)                                  baseline
  Periodic      sliding-window retrain every PERIOD batches, no detector       "do we even
                                                                               need a detector?"
  Full          on alarm: retrain the whole stack on ALL labelled data so far  memory
  Sliding       on alarm: retrain the whole stack on the last WINDOW batches   plasticity
  Incremental   on alarm: add trees to each base learner on the last WINDOW    cheap update
  Reweight      on alarm: keep base learners frozen, refit ONLY the meta-      X-STACK's
                learner on the last WINDOW (drift-aware re-weighting)          cheapest fix
After every adaptation the monitor re-references itself on the most recent traffic.

Extra experiment - TTL shortcut test (from Phase 3's SHAP finding):
  retrain the static model WITHOUT the TTL features and see if it transfers better.

Input : data/processed/stream.parquet, meta.json, models/static_stack.joblib
Output: data/processed/phase4/strategy_summary.csv, batch_counts.csv, retrain_log.csv,
        ttl_ablation.json, summary.json, phase4_report.png

Run    : python phase4_adaptation.py        (about 30-45 min on a laptop)
"""
import json
import time
import warnings
from pathlib import Path

import __main__
import joblib
import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd
import polars as pl
from river import drift
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

import phase2_static_baseline as p2
from phase2_static_baseline import THRESHOLD, StackEnsemble
from phase3_drift_detectors import pred_psi, shap_profile

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
__main__.StackEnsemble = StackEnsemble  # lets joblib load the Phase 2 model

# ----------------------------------------------------------------- config
DATA = Path("data/processed")
OUT = DATA / "phase4"
MODEL = Path("models/static_stack.joblib")
STRATEGIES = ["Static", "Periodic", "Full", "Sliding", "Incremental", "Reweight"]
BATCH = 2_000          # flows per step (same as Phase 3)
LABEL_DELAY = 5        # batches until labels arrive (10,000 flows)
MIN_NEW = 5            # labelled batches needed after an alarm before adapting
WINDOW = 20            # batches used by Sliding / Incremental / Reweight (40,000 flows)
FULL_MAX = 100_000     # cap on rows for Full retrain (stratified sample)
COOLDOWN = 30          # batches after an adaptation before the monitor may fire again
PERIOD = 50            # Periodic strategy: retrain every PERIOD batches
ADAPT_TREES = 100      # trees per base learner when a stack is retrained
ADD_TREES = 50         # trees added per base learner by Incremental
ABLATION_TREES = 300   # TTL test uses the same size as the Phase 2 model
RUN_TTL_ABLATION = True
VOTES, PERSIST = 2, 3  # monitor: 2 of 3 detectors, 3 batches in a row
GUARD_F1 = 0.6         # F1 guard: re-adapt if labelled F1 since the last adaptation is below
CALIB_FRAC, SIGMA = 0.30, 3.0
KS_REF_SAMPLE, SHAP_SAMPLE = 5_000, 400
MIN_CLASS = 30         # never train on a window with fewer attacks (or benign) than this
ROLL = 10              # batches in the rolling-F1 curve
SEED = 42
rng = np.random.default_rng(SEED)


# --------------------------------------------------------------- monitor
class DriftMonitor:
    """Label-free drift monitor: KS distance + Pred-PSI + SHAP-drift, 2-of-3 vote."""

    NAMES = ["KS", "Pred-PSI", "SHAP-drift"]

    def __init__(self, model, X_recent):
        n_ref = int(len(X_recent) * (1 - CALIB_FRAC))
        ref, cal = X_recent[:n_ref], X_recent[n_ref:]
        self.model = model
        self.booster = model.bases["XGBoost"].get_booster()
        self.ks_ref = ref[rng.choice(len(ref), min(KS_REF_SAMPLE, len(ref)), replace=False)]
        self.ref_pred = model.predict_proba(ref)
        self.ref_shap = shap_profile(
            self.booster, ref[rng.choice(len(ref), min(10_000, len(ref)), replace=False)])
        cal_scores = [self.scores(cal[s:s + BATCH], model.predict_proba(cal[s:s + BATCH]))
                      for s in range(0, len(cal) - BATCH + 1, BATCH)]
        c = pd.DataFrame(cal_scores)
        self.thr = {k: float(max(c[k].mean() + SIGMA * c[k].std(ddof=0),
                                 c[k].max() * 1.1, 1e-6)) for k in self.NAMES}
        self.run = 0

    def scores(self, xb, pb):
        d = xb.shape[1]
        sample = xb[rng.choice(len(xb), min(SHAP_SAMPLE, len(xb)), replace=False)]
        return {
            "KS": float(np.mean([ks_2samp(self.ks_ref[:, j], xb[:, j],
                                          method="asymp").statistic for j in range(d)])),
            "Pred-PSI": pred_psi(self.ref_pred, pb),
            "SHAP-drift": float(jensenshannon(self.ref_shap,
                                              shap_profile(self.booster, sample))),
        }

    def update(self, xb, pb):
        sc = self.scores(xb, pb)
        votes = sum(sc[k] > self.thr[k] for k in self.NAMES)
        self.run = self.run + 1 if votes >= VOTES else 0
        if self.run >= PERSIST:
            self.run = 0
            return True
        return False


# ------------------------------------------------------- adaptation moves
def can_train(y):
    return y.sum() >= MIN_CLASS and (len(y) - y.sum()) >= MIN_CLASS


def retrain_stack(X, y):
    p2.N_TREES = ADAPT_TREES
    return StackEnsemble().fit(X, y)


def new_meta(names, bases, X, y):
    m = StackEnsemble.__new__(StackEnsemble)
    m.names, m.bases = names, bases
    b = np.column_stack([bases[n].predict_proba(X)[:, 1] for n in names])
    m.meta = LogisticRegression(max_iter=1000).fit(StackEnsemble._z(b), y)
    m.meta_weights = {n: round(float(w), 3) for n, w in zip(names, m.meta.coef_[0])}
    return m


def incremental(model, X, y):
    pos = max(int(y.sum()), 1)
    p2.N_TREES = ADD_TREES
    makers = p2.base_learners((len(y) - pos) / pos)
    old, bases = model.bases, {}
    warm = {"XGBoost": {"xgb_model": old["XGBoost"].get_booster()},
            "LightGBM": {"init_model": old["LightGBM"].booster_},
            "CatBoost": {"init_model": old["CatBoost"]}}
    for n in model.names:
        try:
            bases[n] = makers[n]().fit(X, y, **warm[n])
        except Exception as e:  # keep the old learner if warm start is not possible
            print(f"      [warn] {n} warm start failed ({type(e).__name__}); kept old")
            bases[n] = old[n]
    return new_meta(model.names, bases, X, y)


def reweight(model, X, y):
    return new_meta(model.names, model.bases, X, y)


# ------------------------------------------------------------- one replay
def replay(name, static, X, y, st, n_b, warm_rows, boundary):
    model = static
    uses_monitor = name in ("Full", "Sliding", "Incremental", "Reweight")
    monitor = DriftMonitor(model, X[warm_rows]) if uses_monitor else None
    ph = drift.PageHinkley(min_instances=10, delta=0.005, threshold=1.0)
    pending, cooldown_until, last_adapt = None, -1, 0
    counts, log = np.zeros((n_b, 4), dtype=np.int64), []
    errors = np.zeros(n_b)
    t_pred = 0.0

    def rows(a, b):  # stream rows of batches a..b inclusive
        a = max(a, 0)
        return st[a * BATCH:(b + 1) * BATCH]

    for t in range(n_b):
        b = rows(t, t)
        xb, yb = X[b], y[b]
        t0 = time.perf_counter()
        pb = model.predict_proba(xb)
        t_pred += time.perf_counter() - t0
        yh = (pb >= THRESHOLD).astype(int)
        counts[t] = [((yh == 1) & (yb == 1)).sum(), ((yh == 1) & (yb == 0)).sum(),
                     ((yh == 0) & (yb == 1)).sum(), ((yh == 0) & (yb == 0)).sum()]
        errors[t] = (yh != yb).mean()

        trigger = None
        if name == "Periodic" and t > 0 and t % PERIOD == 0:
            trigger = "schedule"
        if uses_monitor:
            fast = monitor.update(xb, pb) if pending is None and t >= cooldown_until else False
            safe = guard = False
            lab_end = t - LABEL_DELAY  # labels of this older batch just arrived
            if lab_end >= 0:
                ph.update(errors[lab_end])
                free = pending is None and t >= cooldown_until
                safe = ph.drift_detected and free
                if free and lab_end - last_adapt + 1 >= MIN_NEW:
                    lab = counts[max(last_adapt, lab_end - WINDOW + 1):lab_end + 1].sum(0)
                    guard = lab[0] + lab[2] >= MIN_CLASS and f1(lab) < GUARD_F1
            if fast or safe or guard:
                pending = t
                log.append({"strategy": name, "batch": t, "event": "alarm",
                            "source": "label-free vote" if fast else
                            "delayed labels (PH)" if safe else "F1 guard"})
            if pending is not None and t - LABEL_DELAY >= pending + MIN_NEW - 1:
                trigger = "alarm"
        if trigger is None:
            continue

        last_lab = t - LABEL_DELAY  # newest batch whose labels have arrived
        if name == "Full":
            tr = np.r_[warm_rows, rows(0, last_lab)]
            if len(tr) > FULL_MAX and can_train(y[tr]):
                tr, _ = train_test_split(tr, train_size=FULL_MAX, stratify=y[tr],
                                         random_state=SEED)
        else:
            tr = rows(last_lab - WINDOW + 1, last_lab)
        if not can_train(y[tr]):
            continue  # not enough of both classes yet - wait for more labels

        t0 = time.perf_counter()
        if name in ("Periodic", "Full", "Sliding"):
            model = retrain_stack(X[tr], y[tr])
        elif name == "Incremental":
            model = incremental(model, X[tr], y[tr])
        elif name == "Reweight":
            model = reweight(model, X[tr], y[tr])
        secs = time.perf_counter() - t0
        log.append({"strategy": name, "batch": t, "event": "adapt", "seconds": round(secs, 1),
                    "train_rows": int(len(tr)), "before_drift": t < boundary,
                    **{f"w_{k}": v for k, v in model.meta_weights.items()}})
        print(f"    {name}: adapted at batch {t} ({len(tr):,} rows, {secs:.0f}s) "
              f"weights {model.meta_weights}")
        if uses_monitor:
            monitor = DriftMonitor(model, X[rows(t - WINDOW + 1, t)])
            ph = drift.PageHinkley(min_instances=10, delta=0.005, threshold=1.0)
            pending, cooldown_until, last_adapt = None, t + COOLDOWN, t
    return counts, log


# ----------------------------------------------------------------- scoring
def f1(c):
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    den = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((tp + fn) > 0, 2 * tp / den, np.nan)


def rolling_f1(c, k=ROLL):
    cs = np.cumsum(np.vstack([np.zeros((1, 4), dtype=np.int64), c]), axis=0)
    win = cs[k:] - cs[:-k]
    return np.r_[np.full(k - 1, np.nan), f1(win)]


def ttl_ablation(X, y, feats, seg, split, st, boundary_row):
    ttl = [i for i, f in enumerate(feats) if "TTL" in f.upper()]
    keep = [i for i in range(len(feats)) if i not in ttl]
    if not ttl:
        return None
    print(f"  dropping {[feats[i] for i in ttl]}")
    tr = np.where(split == "warmup")[0]
    if len(tr) > p2.MAX_TRAIN:
        tr, _ = train_test_split(tr, train_size=p2.MAX_TRAIN, stratify=y[tr],
                                 random_state=SEED)
    p2.N_TREES = ABLATION_TREES
    m = StackEnsemble().fit(X[tr][:, keep], y[tr])
    res = {"dropped_features": [feats[i] for i in ttl]}
    home = seg[st[0]]
    for era in dict.fromkeys(seg[st]):
        r = st[seg[st] == era]
        p = m.predict_proba(X[r][:, keep])
        yh = (p >= THRESHOLD).astype(int)
        c = np.array([((yh == 1) & (y[r] == 1)).sum(), ((yh == 1) & (y[r] == 0)).sum(),
                      ((yh == 0) & (y[r] == 1)).sum(), 0])
        res[f"f1_without_ttl_{era}"] = round(float(f1(c)), 4)
    res["home_network"] = home
    return res


# ------------------------------------------------------------------- main
def main():
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(MODEL)
    static, feats = bundle["model"], bundle["features"]
    df = pl.read_parquet(DATA / "stream.parquet")
    X = df.select(feats).to_numpy().astype(np.float32)
    y = df["label"].to_numpy().astype(int)
    seg = df["segment"].to_numpy()
    split = df["split"].to_numpy()
    warm_rows = np.where(split == "warmup")[0]
    st = np.where(split == "stream")[0]
    n_b = len(st) // BATCH
    bseg = np.array([pd.Series(seg[st[i * BATCH:(i + 1) * BATCH]]).mode()[0]
                     for i in range(n_b)])
    home = seg[0]
    new_eras = [e for e in dict.fromkeys(bseg) if e != home]
    boundary = int(np.where(bseg == new_eras[0])[0][0]) if new_eras else n_b
    print(f"{n_b} batches of {BATCH:,} flows | network change at batch {boundary}")

    all_counts, all_logs = {}, []
    for i, s in enumerate(STRATEGIES, 1):
        print(f"[{i}/{len(STRATEGIES)}] {s}")
        t0 = time.time()
        c, log = replay(s, static, X, y, st, n_b, warm_rows, boundary)
        all_counts[s], all_logs = c, all_logs + log
        print(f"  done in {time.time() - t0:.0f}s")

    abl = None
    if RUN_TTL_ABLATION:
        print("[+] TTL shortcut test")
        abl = ttl_ablation(X, y, feats, seg, split, st, boundary)
        if abl:
            (OUT / "ttl_ablation.json").write_text(json.dumps(abl, indent=2))

    # ---------------- tables
    log_df = pd.DataFrame(all_logs)
    log_df.to_csv(OUT / "retrain_log.csv", index=False)
    rows = []
    for s, c in all_counts.items():
        post, pre = c[boundary:].sum(0), c[:boundary].sum(0)
        rf = rolling_f1(c)
        rec = next((j - boundary for j in range(boundary, n_b) if rf[j] >= 0.8), None)
        a = log_df[(log_df.get("strategy") == s) & (log_df.get("event") == "adapt")] \
            if len(log_df) else pd.DataFrame()
        rows.append({
            "strategy": s,
            "f1_home_stream": round(float(f1(pre)), 4),
            "f1_after_drift": round(float(f1(post)), 4),
            "recall_after_drift": round(float(post[0] / max(post[0] + post[2], 1)), 4),
            "fpr_after_drift": round(float(post[1] / max(post[1] + post[3], 1)), 4),
            "batches_to_f1_0.8": rec,
            "adaptations": int(len(a)),
            "adaptations_before_drift": int(a["before_drift"].sum()) if len(a) else 0,
            "adapt_seconds_total": round(float(a["seconds"].sum()), 1) if len(a) else 0.0,
        })
        if len(log_df) and "source" in log_df:
            al = log_df[(log_df["strategy"] == s) & (log_df["event"] == "alarm")]
            rows[-1]["alarms_label_free"] = int((al["source"] == "label-free vote").sum())
            rows[-1]["alarms_page_hinkley"] = int((al["source"] == "delayed labels (PH)").sum())
            rows[-1]["alarms_f1_guard"] = int((al["source"] == "F1 guard").sum())
    sm = pd.DataFrame(rows)
    sm.to_csv(OUT / "strategy_summary.csv", index=False)
    bc = pd.concat([pd.DataFrame(c, columns=["tp", "fp", "fn", "tn"]).assign(strategy=s,
                    batch=np.arange(n_b)) for s, c in all_counts.items()])
    bc.to_csv(OUT / "batch_counts.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps({
        "batch_size": BATCH, "label_delay_batches": LABEL_DELAY, "window_batches": WINDOW,
        "drift_batch": boundary, "strategies": sm.replace({np.nan: None}).to_dict("records"),
        "ttl_ablation": abl}, indent=2, default=float))

    # ---------------- chart
    colors = dict(zip(STRATEGIES, ["crimson", "#999999", "#1b9e77", "#7570b3",
                                   "#e6ab02", "#e7298a"]))
    fig = plt.figure(figsize=(15, 13))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 1], hspace=0.35, wspace=0.35)
    a0 = fig.add_subplot(gs[0, :])
    for s, c in all_counts.items():
        a0.plot(np.arange(n_b), rolling_f1(c), color=colors[s], lw=1.6 if s in
                ("Static", "Reweight") else 1.1, label=s)
        if len(log_df):
            ad = log_df[(log_df["strategy"] == s) & (log_df["event"] == "adapt")]
            a0.scatter(ad["batch"], np.full(len(ad), 1.03 + 0.012 * STRATEGIES.index(s)),
                       marker="|", s=60, color=colors[s])
    a0.axvline(boundary, color="black", ls=":", lw=1.2)
    a0.text(boundary + 3, 0.93, new_eras[0] if new_eras else "", fontweight="bold",
            transform=a0.get_xaxis_transform())
    a0.set_ylim(-0.02, 1.1)
    a0.set_xlabel(f"Batch ({BATCH:,} flows)   |   ticks on top = adaptations")
    a0.set_ylabel(f"Rolling F1 ({ROLL} batches)")
    a0.set_title("X-STACK NIDS - detect, adapt, recover  "
                 f"(labels arrive {LABEL_DELAY * BATCH:,} flows late)")
    a0.legend(ncol=6, loc="lower left", fontsize=9)

    a1 = fig.add_subplot(gs[1, 0])
    a1.barh(sm["strategy"], sm["f1_after_drift"], color=[colors[s] for s in sm["strategy"]])
    for yv, (v, n) in enumerate(zip(sm["f1_after_drift"], sm["adaptations"])):
        a1.text(v, yv, f"  {v:.2f}  ({n} adapt.)", va="center", fontsize=8)
    a1.set_xlim(0, 1.25)
    a1.invert_yaxis()
    a1.set_title(f"F1 on {new_eras[0] if new_eras else 'new network'}")

    a2 = fig.add_subplot(gs[1, 1])
    for _, r in sm.iterrows():
        a2.scatter(max(r["adapt_seconds_total"], 0.1), r["f1_after_drift"], s=90,
                   color=colors[r["strategy"]])
        a2.annotate(r["strategy"], (max(r["adapt_seconds_total"], 0.1), r["f1_after_drift"]),
                    fontsize=8, xytext=(5, 4), textcoords="offset points")
    a2.set_xscale("log")
    a2.set_xlabel("Total adaptation time (s, log)")
    a2.set_ylabel("F1 after drift")
    a2.set_title("Accuracy vs cost")

    a3 = fig.add_subplot(gs[1, 2])
    if abl:
        eras = [k.replace("f1_without_ttl_", "") for k in abl if k.startswith("f1_without")]
        with_ttl = [float(f1(all_counts["Static"][:boundary].sum(0))),
                    float(f1(all_counts["Static"][boundary:].sum(0)))][:len(eras)]
        without = [abl[f"f1_without_ttl_{e}"] for e in eras]
        xs = np.arange(len(eras))
        a3.bar(xs - 0.2, with_ttl, 0.4, color="crimson", label="with TTL")
        a3.bar(xs + 0.2, without, 0.4, color="#1b9e77", label="without TTL")
        for x_, v1, v2 in zip(xs, with_ttl, without):
            a3.text(x_ - 0.2, v1 + 0.02, f"{v1:.2f}", ha="center", fontsize=8)
            a3.text(x_ + 0.2, v2 + 0.02, f"{v2:.2f}", ha="center", fontsize=8)
        a3.set_xticks(xs, eras)
        a3.set_ylim(0, 1.1)
        a3.legend(fontsize=8)
    a3.set_title("TTL shortcut test (static model)")
    plt.savefig(OUT / "phase4_report.png", dpi=150, bbox_inches="tight")

    print("\n=== Phase 4 summary ===")
    print(sm.to_string(index=False))
    if abl:
        print("\nTTL shortcut test:", {k: v for k, v in abl.items() if k.startswith("f1")})
    rw = log_df[(log_df.get("strategy") == "Reweight") & (log_df.get("event") == "adapt")] \
        if len(log_df) else pd.DataFrame()
    if len(rw):
        print("\nReweight - meta-learner weights after each adaptation:")
        print(rw[["batch"] + [c for c in rw if c.startswith("w_")]].to_string(index=False))
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min -> {OUT}/")


if __name__ == "__main__":
    main()
