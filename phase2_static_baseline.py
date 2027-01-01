"""
X-STACK NIDS - Phase 2: Stacking ensemble + proof that a STATIC model fails under drift.

Story this script produces:
  1. Train a stacking ensemble (XGBoost + LightGBM + CatBoost -> logistic meta-learner)
     on the warm-up data of the FIRST network only (never retrained).
  2. Replay the rest of the stream window by window and score it.
  3. Show: high F1 on the home network, collapse on the new network(s).
  4. Control experiment: the SAME ensemble trained on labelled data from the new network
     ("in-domain reference") - proves the drop is caused by drift, not by a harder task.
  5. Link to Phase 1: correlation between PSI drift and F1 per window.

Input : data/processed/stream.parquet, meta.json, window_stats.csv   (from Phase 1)
Output: data/processed/phase2/window_metrics.csv  - per-window scores
        data/processed/phase2/summary.json        - headline numbers
        data/processed/phase2/phase2_report.png   - 3-panel chart
        models/static_stack.joblib                - frozen model (reused in Phases 3-4)

Install: pip install xgboost lightgbm catboost scikit-learn scipy joblib
Run    : python phase2_static_baseline.py
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------- config
DATA = Path("data/processed")
OUT = DATA / "phase2"
MODELS = Path("models")
MAX_TRAIN = 300_000   # cap on training rows (speed); raise if you have time/RAM
N_TREES = 300
K_FOLDS = 3           # out-of-fold predictions for the meta-learner
REF_FRAC = 0.20       # share of each new network used to train the in-domain reference
THRESHOLD = 0.5
SEED = 42


# -------------------------------------------------------------- ensemble
def base_learners(pos_weight: float):
    return {
        "XGBoost": lambda: XGBClassifier(
            n_estimators=N_TREES, max_depth=8, learning_rate=0.1, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", scale_pos_weight=pos_weight,
            eval_metric="logloss", n_jobs=-1, random_state=SEED, verbosity=0),
        "LightGBM": lambda: LGBMClassifier(
            n_estimators=N_TREES, num_leaves=63, learning_rate=0.1, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=pos_weight,
            n_jobs=-1, random_state=SEED, verbose=-1),
        "CatBoost": lambda: CatBoostClassifier(
            iterations=N_TREES, depth=8, learning_rate=0.1,
            scale_pos_weight=pos_weight, thread_count=-1, random_seed=SEED, verbose=0),
    }


class StackEnsemble:
    """3 gradient-boosted base learners -> logistic-regression meta-learner.
    The meta-learner is trained on OUT-OF-FOLD base predictions (no leakage)."""

    def fit(self, X, y):
        pos = max(int(y.sum()), 1)
        makers = base_learners((len(y) - pos) / pos)
        self.names = list(makers)
        oof = np.zeros((len(y), len(makers)), dtype=np.float32)
        kf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
        for f, (tr, va) in enumerate(kf.split(X, y), 1):
            for j, make in enumerate(makers.values()):
                m = make().fit(X[tr], y[tr])
                oof[va, j] = m.predict_proba(X[va])[:, 1]
            print(f"    fold {f}/{K_FOLDS} done")
        self.bases = {n: make().fit(X, y) for n, make in makers.items()}
        self.meta = LogisticRegression(max_iter=1000).fit(self._z(oof), y)
        self.meta_weights = {n: round(float(w), 3) for n, w in zip(self.names, self.meta.coef_[0])}
        return self

    @staticmethod
    def _z(p):
        return logit(np.clip(p, 1e-6, 1 - 1e-6))

    def base_proba(self, X):
        return np.column_stack([self.bases[n].predict_proba(X)[:, 1] for n in self.names])

    def predict_proba(self, X, base=None):
        b = self.base_proba(X) if base is None else base
        return self.meta.predict_proba(self._z(b))[:, 1]


# --------------------------------------------------------------- metrics
def score(y, p):
    yhat = (p >= THRESHOLD).astype(int)
    has_pos, has_neg = y.sum() > 0, (y == 0).sum() > 0
    return {
        "f1": f1_score(y, yhat) if has_pos else np.nan,
        "precision": precision_score(y, yhat, zero_division=0) if has_pos else np.nan,
        "recall": recall_score(y, yhat) if has_pos else np.nan,
        "auc": roc_auc_score(y, p) if has_pos and has_neg else np.nan,
        "fpr": float(yhat[y == 0].mean()) if has_neg else np.nan,
    }


# ------------------------------------------------------------------- main
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    meta = json.loads((DATA / "meta.json").read_text())
    feats = meta["features"]
    df = pl.read_parquet(DATA / "stream.parquet")
    X = df.select(feats).to_numpy().astype(np.float32)
    y = df["label"].to_numpy().astype(int)
    seg = df["segment"].to_numpy()
    win = df["window"].to_numpy()
    split = df["split"].to_numpy()
    eras = list(dict.fromkeys(seg))
    home = eras[0]

    # 1. Train the static model on the first network's warm-up only
    print(f"[1/4] Training static stack on {home} warm-up")
    tr = np.where(split == "warmup")[0]
    if len(tr) > MAX_TRAIN:
        tr, _ = train_test_split(tr, train_size=MAX_TRAIN, stratify=y[tr], random_state=SEED)
    print(f"  {len(tr):,} flows, attack rate {y[tr].mean():.1%}")
    static = StackEnsemble().fit(X[tr], y[tr])
    print(f"  meta-learner weights: {static.meta_weights}")
    joblib.dump({"model": static, "features": feats}, MODELS / "static_stack.joblib")

    # 2. Score the whole stream (base learners + stack)
    print("[2/4] Scoring the stream")
    st = split == "stream"
    base_p = static.base_proba(X[st])
    stack_p = static.predict_proba(X[st], base=base_p)
    preds = {"Stack": stack_p, **{n: base_p[:, j] for j, n in enumerate(static.names)}}

    # 3. In-domain reference for every new network (upper bound without drift)
    print("[3/4] In-domain reference models")
    ref_p = np.full(len(y), np.nan, dtype=np.float32)
    ref_test = np.zeros(len(y), dtype=bool)
    for era in eras[1:]:
        idx = np.where(seg == era)[0]
        if y[idx].sum() < 20:
            print(f"  [skip] {era}: too few attacks for a reference model")
            continue
        r_tr, r_te = train_test_split(idx, train_size=REF_FRAC, stratify=y[idx],
                                      random_state=SEED)
        if len(r_tr) > MAX_TRAIN:
            r_tr, _ = train_test_split(r_tr, train_size=MAX_TRAIN, stratify=y[r_tr],
                                       random_state=SEED)
        print(f"  {era}: training on {len(r_tr):,} labelled flows")
        ref = StackEnsemble().fit(X[r_tr], y[r_tr])
        ref_p[r_te] = ref.predict_proba(X[r_te])
        ref_test[r_te] = True

    # 4. Metrics per window, per era, and vs Phase 1 drift
    print("[4/4] Metrics + report")
    st_idx = np.where(st)[0]
    rows = []
    for w in np.unique(win[st]):
        m = win[st] == w
        r = {"window": int(w), "segment": seg[st][m][0], "n": int(m.sum()),
             "attack_rate": float(y[st][m].mean())}
        for name, p in preds.items():
            for k, v in score(y[st][m], p[m]).items():
                r[f"{name}_{k}"] = v
        rm = ref_test[st_idx] & m
        if rm.sum() > 0:
            for k, v in score(y[st_idx][rm], ref_p[st_idx][rm]).items():
                r[f"Reference_{k}"] = v
        rows.append(r)
    wm = pd.DataFrame(rows)
    ws = pd.read_csv(DATA / "window_stats.csv")[["window", "mean_psi"]]
    wm = wm.merge(ws, on="window", how="left")
    wm.to_csv(OUT / "window_metrics.csv", index=False)

    era_rows = []
    for era in eras:
        m = seg[st] == era
        if not m.any():
            continue
        r = {"segment": era}
        for name, p in preds.items():
            r.update({f"{name}_{k}": v for k, v in score(y[st][m], p[m]).items()})
        rm = ref_test[st_idx] & m
        if rm.any():
            r.update({f"Reference_{k}": v
                      for k, v in score(y[st_idx][rm], ref_p[st_idx][rm]).items()})
        era_rows.append(r)
    em = pd.DataFrame(era_rows).set_index("segment")

    valid = wm.dropna(subset=["Stack_f1", "mean_psi"])
    rho, pval = spearmanr(valid["mean_psi"], valid["Stack_f1"]) if len(valid) > 2 else (np.nan, np.nan)

    home_f1 = em.loc[home, "Stack_f1"]
    new = [e for e in eras[1:] if e in em.index]
    summary = {
        "home_network": home,
        "train_flows": int(len(tr)),
        "meta_learner_weights": {k: float(v) for k, v in static.meta_weights.items()},
        "era_metrics": em.round(4).replace({np.nan: None}).to_dict(orient="index"),
        "f1_drop_pct": {e: round(100 * (1 - em.loc[e, "Stack_f1"] / home_f1), 1)
                        for e in new if home_f1 and not np.isnan(em.loc[e, "Stack_f1"])},
        "spearman_psi_vs_f1": {"rho": None if np.isnan(rho) else round(float(rho), 3),
                               "p_value": None if np.isnan(pval) else float(pval)},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # ---------------- chart
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=0.35, wspace=0.25)
    a0 = fig.add_subplot(gs[0, :])
    a0.plot(wm["window"], wm["Stack_f1"], "o-", color="crimson", lw=2,
            label=f"Static stack (trained on {home} only)")
    if "Reference_f1" in wm:
        a0.plot(wm["window"], wm["Reference_f1"], "s--", color="seagreen", lw=1.5,
                label="In-domain reference (no drift)")
    a0.set_ylim(-0.05, 1.05)
    a0.set_ylabel("F1 (attack class)")
    a0.set_xlabel("Window")
    a0.set_title("X-STACK NIDS - a static model collapses when the network changes")
    tw = a0.twinx()
    tw.fill_between(wm["window"], wm["mean_psi"], color="navy", alpha=0.12, step="mid",
                    label="Mean PSI (Phase 1)")
    tw.set_ylabel("Mean PSI")
    for b in wm.index[wm["segment"].ne(wm["segment"].shift())]:
        x = wm.loc[b, "window"]
        a0.axvline(x - 0.5, color="black", ls=":", lw=1)
        a0.text(x - 0.3, 1.0, wm.loc[b, "segment"], fontsize=9, fontweight="bold")
    h1, l1 = a0.get_legend_handles_labels()
    h2, l2 = tw.get_legend_handles_labels()
    a0.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=9)

    a1 = fig.add_subplot(gs[1, 0])
    cols = [c for c in ["XGBoost", "LightGBM", "CatBoost", "Stack", "Reference"]
            if f"{c}_f1" in em]
    em[[f"{c}_f1" for c in cols]].set_axis(cols, axis=1).plot.bar(
        ax=a1, rot=0, width=0.8,
        color=["#8da0cb", "#66c2a5", "#fc8d62", "crimson", "seagreen"][:len(cols)])
    a1.set_ylim(0, 1.05)
    a1.set_ylabel("F1")
    a1.set_xlabel("")
    a1.set_title("F1 per network - base learners vs stack vs reference")
    a1.legend(fontsize=8, ncol=2)

    a2 = fig.add_subplot(gs[1, 1])
    for era, c in zip(eras, plt.cm.tab10.colors):
        d = valid[valid["segment"] == era]
        a2.scatter(d["mean_psi"], d["Stack_f1"], s=40, color=c, label=era)
    a2.set_xlabel("Mean PSI of window")
    a2.set_ylabel("Static stack F1")
    a2.set_title(f"Drift vs F1 per window  (Spearman rho = {rho:.2f})")
    a2.legend(fontsize=8)
    plt.savefig(OUT / "phase2_report.png", dpi=150, bbox_inches="tight")

    # ---------------- console summary
    show = [c for c in ["Stack_f1", "Stack_precision", "Stack_recall", "Stack_auc",
                        "Stack_fpr", "Reference_f1"] if c in em]
    print("\n=== Phase 2 summary ===")
    print(em[show].round(3).to_string())
    for e, d in summary["f1_drop_pct"].items():
        print(f"F1 drop on {e}: {d}% vs {home}")
    print(f"Spearman(PSI, F1) per window: rho = {rho:.3f}")
    print(f"\nDone in {time.time() - t0:.0f}s -> {OUT}/ and {MODELS}/")


if __name__ == "__main__":
    main()
