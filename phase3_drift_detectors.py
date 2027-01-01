"""
X-STACK NIDS - Phase 3: Drift detection engine - 6 detectors, head to head.

Question: when the network changes, which detector notices first, with the fewest
false alarms, and WITHOUT needing attack labels?

Detectors (all run on the same stream, in batches of BATCH flows):
  Error-based   (need true labels -> in reality labels arrive late)
    1. ADWIN        on the static model's batch error rate
    2. Page-Hinkley on the static model's batch error rate
  Data-based    (no labels)
    3. PSI          mean Population Stability Index over all features
    4. KS           mean Kolmogorov-Smirnov distance D over all features (effect size)
  Model-based   (no labels)
    5. Pred-PSI     PSI of the model's predicted attack probabilities
    6. SHAP-drift   Jensen-Shannon distance between the batch's SHAP attribution profile
                    and the reference profile  <- X-STACK's explainable detector

Fairness rule: every unlabelled detector gets its threshold from the SAME calibration
data (held-out tail of the home network's warm-up): mean + 3*std of its scores.
Nothing from the new network is used to tune anything.

Metrics per detector:
  delay         flows between the real network change and the first alarm
  false alarms  alarm events while still on the home network (stable period)
  needs labels  yes / no
  cost          milliseconds per batch

Input : data/processed/stream.parquet, meta.json, models/static_stack.joblib
Output: data/processed/phase3/batch_scores.csv, detector_summary.csv,
        shap_shift.csv, summary.json, phase3_report.png

Install: pip install river
Run    : python phase3_drift_detectors.py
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
from xgboost import DMatrix

from phase2_static_baseline import THRESHOLD, StackEnsemble

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
__main__.StackEnsemble = StackEnsemble  # lets joblib load the Phase 2 model

# ----------------------------------------------------------------- config
DATA = Path("data/processed")
OUT = DATA / "phase3"
MODEL = Path("models/static_stack.joblib")
BATCH = 2_000          # flows per detection step
CALIB_FRAC = 0.30      # tail of warm-up held out to calibrate thresholds
KS_REF_SAMPLE = 5_000  # reference rows used by the KS test
SIGMA = 3.0            # threshold = mean + SIGMA * std on calibration batches
SHAP_SAMPLE = 400      # rows per batch explained with TreeSHAP (speed; profile is stable)
PERSIST = 3            # persistence rule: alarm only after PERSIST drifted batches in a row
                       # (applied equally to every label-free detector; raw results kept too)
SEED = 42
DETECTORS = ["ADWIN", "PageHinkley", "PSI", "KS", "Pred-PSI", "SHAP-drift"]
NEEDS_LABELS = {"ADWIN": True, "PageHinkley": True, "PSI": False, "KS": False,
                "Pred-PSI": False, "SHAP-drift": False}


# ------------------------------------------------------------ score makers
class PSIScorer:
    def __init__(self, ref, bins=10):
        self.edges, self.ref_p = [], []
        for j in range(ref.shape[1]):
            e = np.unique(np.quantile(ref[:, j], np.linspace(0, 1, bins + 1)))
            if len(e) < 3:
                e = np.array([-np.inf, np.median(ref[:, j]), np.inf])
            e[0], e[-1] = -np.inf, np.inf
            self.edges.append(e)
            self.ref_p.append(np.histogram(ref[:, j], e)[0] / len(ref))

    def __call__(self, x):
        out = []
        for j, (e, r) in enumerate(zip(self.edges, self.ref_p)):
            c = np.histogram(x[:, j], e)[0] / len(x)
            r_, c_ = np.clip(r, 1e-6, None), np.clip(c, 1e-6, None)
            out.append(np.sum((c_ - r_) * np.log(c_ / r_)))
        return np.array(out)


def pred_psi(ref_p, p, bins=np.linspace(0, 1, 11)):
    r = np.clip(np.histogram(ref_p, bins)[0] / len(ref_p), 1e-6, None)
    c = np.clip(np.histogram(p, bins)[0] / len(p), 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


def shap_profile(booster, x):
    """Mean |SHAP| per feature (native TreeSHAP in XGBoost), normalised to sum 1."""
    phi = booster.predict(DMatrix(x), pred_contribs=True)[:, :-1]  # drop bias column
    imp = np.abs(phi).mean(axis=0)
    return imp / max(imp.sum(), 1e-12)


# ------------------------------------------------------------------- main
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    bundle = joblib.load(MODEL)
    model, feats = bundle["model"], bundle["features"]
    booster = model.bases["XGBoost"].get_booster()

    df = pl.read_parquet(DATA / "stream.parquet")
    X = df.select(feats).to_numpy().astype(np.float32)
    y = df["label"].to_numpy().astype(int)
    seg = df["segment"].to_numpy()
    split = df["split"].to_numpy()
    home = seg[0]

    # 1. Reference vs calibration (both from the home network's warm-up)
    print("[1/4] Building reference + calibrating thresholds")
    wu = np.where(split == "warmup")[0]
    n_ref = int(len(wu) * (1 - CALIB_FRAC))
    ref_idx, cal_idx = wu[:n_ref], wu[n_ref:]
    Xref = X[ref_idx]
    psi = PSIScorer(Xref)
    ks_ref = Xref[rng.choice(len(Xref), min(KS_REF_SAMPLE, len(Xref)), replace=False)]
    ref_pred = model.predict_proba(Xref)
    ref_shap = shap_profile(booster, Xref[rng.choice(len(Xref), min(20_000, len(Xref)),
                                                     replace=False)])
    d = X.shape[1]

    fns = {
        "PSI": lambda xb, pb: float(psi(xb).mean()),
        # mean KS distance D (effect size). p-values reject almost everything at
        # this sample size, even inside the home network, so they are not used.
        "KS": lambda xb, pb: float(np.mean([ks_2samp(ks_ref[:, j], xb[:, j],
                                                     method="asymp").statistic
                                            for j in range(d)])),
        "Pred-PSI": lambda xb, pb: pred_psi(ref_pred, pb),
        "SHAP-drift": lambda xb, pb: float(jensenshannon(
            ref_shap, shap_profile(booster, xb[rng.choice(len(xb), min(SHAP_SAMPLE, len(xb)),
                                                          replace=False)]))),
    }

    def unlabelled_scores(xb, pb, timing=None):
        out = {}
        for k, fn in fns.items():
            t = time.perf_counter()
            out[k] = fn(xb, pb)
            if timing is not None:
                timing[k] += time.perf_counter() - t
        return out

    cal = []
    for s in range(0, len(cal_idx) - BATCH + 1, BATCH):
        b = cal_idx[s:s + BATCH]
        cal.append(unlabelled_scores(X[b], model.predict_proba(X[b])))
    cal = pd.DataFrame(cal)
    floor = {}
    thr = {c: float(max(cal[c].mean() + SIGMA * cal[c].std(), cal[c].max() * 1.1,
                        floor.get(c, 1e-6)))
           for c in cal}
    print(f"  {len(cal)} calibration batches -> thresholds "
          + ", ".join(f"{k}={v:.4f}" for k, v in thr.items()))

    # 2. Run every detector over the stream
    print("[2/4] Streaming")
    st = np.where(split == "stream")[0]
    n_b = len(st) // BATCH
    adwin = drift.ADWIN()
    ph = drift.PageHinkley(min_instances=10, delta=0.005, threshold=1.0)
    rows, cost = [], {k: 0.0 for k in DETECTORS}
    for i in range(n_b):
        b = st[i * BATCH:(i + 1) * BATCH]
        xb, yb = X[b], y[b]
        t = time.perf_counter()
        pb = model.predict_proba(xb)
        err = float(((pb >= THRESHOLD).astype(int) != yb).mean())
        t_pred = time.perf_counter() - t

        t = time.perf_counter()
        adwin.update(err)
        a_hit = adwin.drift_detected
        cost["ADWIN"] += time.perf_counter() - t + t_pred
        t = time.perf_counter()
        ph.update(err)
        p_hit = ph.drift_detected
        cost["PageHinkley"] += time.perf_counter() - t + t_pred

        r = {"batch": i, "segment": pd.Series(seg[b]).mode()[0],
             "first_row": int(b[0]), "attack_rate": float(yb.mean()), "error_rate": err,
             "ADWIN_alarm": a_hit, "PageHinkley_alarm": p_hit}
        sc = unlabelled_scores(xb, pb, timing=cost)
        for k, v in sc.items():
            r[k] = v
            r[f"{k}_alarm"] = v > thr[k]
            if k == "Pred-PSI":
                cost[k] += t_pred  # needs the model's predictions
        rows.append(r)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n_b} batches")
    bs = pd.DataFrame(rows)
    bs.to_csv(OUT / "batch_scores.csv", index=False)

    # 3. Score the detectors
    print("[3/4] Scoring detectors")
    new_eras = [e for e in dict.fromkeys(bs["segment"]) if e != home]
    first_new = {e: int(bs.index[bs["segment"] == e][0]) for e in new_eras}
    b0 = first_new[new_eras[0]] if new_eras else len(bs)
    def evaluate(al, suffix=""):
        events = al & ~np.r_[False, al[:-1]]  # rising edges = alarm events
        r = {f"false_alarms_home{suffix}": int(events[:b0].sum())}
        for e, fb in first_new.items():
            end = next((first_new[x] for x in new_eras if first_new[x] > fb), len(bs))
            hits = np.where(al[fb:end])[0]
            r[f"delay_flows_{e}{suffix}"] = int(hits[0]) * BATCH if len(hits) else None
        return r

    summ = []
    for k in DETECTORS:
        al = bs[f"{k}_alarm"].to_numpy().astype(bool)
        row = {"detector": k, "needs_labels": NEEDS_LABELS[k],
               "ms_per_batch": round(1000 * cost[k] / n_b, 2), **evaluate(al)}
        if NEEDS_LABELS[k]:  # ADWIN / PH already decide internally: same result
            row.update(evaluate(al, f"_k{PERSIST}"))
        else:
            run = pd.Series(al).rolling(PERSIST, min_periods=PERSIST).sum().to_numpy()
            row.update(evaluate(np.nan_to_num(run) >= PERSIST, f"_k{PERSIST}"))
        summ.append(row)
    ds = pd.DataFrame(summ)
    ds.to_csv(OUT / "detector_summary.csv", index=False)

    # Explain the drift: which features' SHAP attribution changed most
    shift = None
    if new_eras:
        e0 = new_eras[0]
        rows_new = st[b0 * BATCH:(first_new.get(new_eras[1], n_b) if len(new_eras) > 1
                                  else n_b) * BATCH]
        sample = rng.choice(rows_new, min(20_000, len(rows_new)), replace=False)
        new_shap = shap_profile(booster, X[sample])
        shift = (pd.DataFrame({"feature": feats, f"share_{home}": ref_shap,
                               f"share_{e0}": new_shap})
                 .assign(change=lambda t: t[f"share_{e0}"] - t[f"share_{home}"])
                 .sort_values("change", key=np.abs, ascending=False))
        shift.to_csv(OUT / "shap_shift.csv", index=False)

    summary = {"batch_size": BATCH, "calibration_batches": len(cal), "thresholds": thr,
               "home_network": home, "stable_batches_home": b0,
               "detectors": ds.replace({np.nan: None}).to_dict(orient="records"),
               "top_shap_shift": None if shift is None else
               shift.head(5)[["feature", "change"]].round(4).to_dict(orient="records")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # 4. Chart
    print("[4/4] Plotting")
    fig = plt.figure(figsize=(15, 19))
    gs = fig.add_gridspec(8, 2, height_ratios=[1] * 6 + [1.5, 0.1], hspace=0.55,
                          wspace=0.3)
    colors = dict(zip(DETECTORS, ["#1b9e77", "#66a61e", "#7570b3", "#e7298a",
                                  "#e6ab02", "crimson"]))
    for r, k in enumerate(DETECTORS):
        ax = fig.add_subplot(gs[r, :])
        if k in ("ADWIN", "PageHinkley"):
            ax.plot(bs["batch"], bs["error_rate"], color="grey", lw=1)
            ax.set_ylabel("error rate", fontsize=8)
            hit = bs[bs[f"{k}_alarm"]]
            ax.scatter(hit["batch"], hit["error_rate"], color=colors[k], s=25, zorder=3,
                       label="detection")
        else:
            ax.plot(bs["batch"], np.clip(bs[k] / thr[k], 1e-2, None), color=colors[k],
                    lw=1.2)
            ax.axhline(1, color="black", ls="--", lw=0.8, label="threshold")
            ax.set_ylabel("score / threshold", fontsize=8)
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        for e, fb in first_new.items():
            ax.axvline(fb, color="black", ls=":", lw=1.2)
            ax.text(fb + 2, 0.85, e, fontsize=8, fontweight="bold",
                    transform=ax.get_xaxis_transform())
        row = ds.set_index("detector").loc[k]
        dly = row.get(f"delay_flows_{new_eras[0]}") if new_eras else None
        ax.set_title(f"{k}  |  labels: {'yes' if NEEDS_LABELS[k] else 'no'}  |  "
                     f"delay: {'missed' if dly is None or pd.isna(dly) else f'{int(dly):,} flows'}"
                     f"  |  false alarms on {home}: {int(row['false_alarms_home'])}",
                     fontsize=10, loc="left")
        ax.legend(loc="upper left", fontsize=7)
        if r == 0:
            fig.text(0.5, 0.905, "X-STACK NIDS - which detector catches the network change "
                     "first?", ha="center", fontsize=14)
    ax_b = fig.add_subplot(gs[6, 0])
    if new_eras:
        dcol = f"delay_flows_{new_eras[0]}_k{PERSIST}"
        vals = ds[dcol].astype(float)
        bars = ax_b.barh(ds["detector"], vals.fillna(0),
                         color=[colors[k] for k in ds["detector"]])
        for bar, v, fa in zip(bars, vals, ds[f"false_alarms_home_k{PERSIST}"]):
            ax_b.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                      f"  {'missed' if np.isnan(v) else f'{int(v):,}'}  | FA {fa}",
                      va="center", fontsize=8)
        ax_b.invert_yaxis()
        ax_b.set_xlabel(f"Detection delay on {new_eras[0]} (flows)   [FA = false alarms]")
        ax_b.set_title(f"Speed vs false alarms (persistence rule: {PERSIST} batches)")
    ax_s = fig.add_subplot(gs[6, 1])
    if shift is not None:
        top = shift.head(10).iloc[::-1]
        y_ = np.arange(len(top))
        ax_s.barh(y_ - 0.2, top[f"share_{home}"], 0.4, label=home, color="#7570b3")
        ax_s.barh(y_ + 0.2, top[f"share_{new_eras[0]}"], 0.4, label=new_eras[0],
                  color="crimson")
        ax_s.set_yticks(y_, top["feature"], fontsize=8)
        ax_s.set_xlabel("Share of model attribution (mean |SHAP|)")
        ax_s.set_title("What the drift changed inside the model")
        ax_s.legend(fontsize=8)
    plt.savefig(OUT / "phase3_report.png", dpi=150, bbox_inches="tight")

    # Console summary
    print("\n=== Phase 3 summary ===")
    base = ["detector", "needs_labels"]
    raw = [c for c in ds if (c.startswith("false_alarms_home") or c.startswith("delay_flows_"))
           and not c.endswith(f"_k{PERSIST}")]
    per = [c for c in ds if c.endswith(f"_k{PERSIST}")]
    print("Raw (alarm on any single drifted batch):")
    print(ds[base + raw + ["ms_per_batch"]].to_string(index=False))
    print(f"\nWith persistence rule ({PERSIST} drifted batches in a row):")
    print(ds[base + per].to_string(index=False))
    if shift is not None:
        print("\nTop SHAP attribution shifts (share change):")
        print(shift.head(5)[["feature", "change"]].round(3).to_string(index=False))
    print(f"\nDone in {time.time() - t0:.0f}s -> {OUT}/")


if __name__ == "__main__":
    main()
