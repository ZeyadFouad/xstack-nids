"""
X-STACK NIDS - Phase 5: Federated learning + differential privacy + a privacy attack.

Scenario: each network is a separate ORGANISATION. Their traffic cannot leave the
building (privacy, law, competition). Can they still train one shared detector?

Settings compared (same MLP detector everywhere):
  Local-<org>     each organisation trains alone                  (no sharing at all)
  Centralised     all data pooled in one place                    (upper bound, NOT private)
  FedAvg          only model weights are shared, averaged by a server  (McMahan et al. 2017)
  FedProx         FedAvg + proximal term for organisations whose data differ (non-IID)
                  (Li et al. 2020) - drift BETWEEN organisations is exactly non-IID data
  FedAvg+DP eps   each organisation trains with DP-SGD (Opacus): per-sample gradient clipping
                  + Gaussian noise, guaranteeing (eps, delta)-differential privacy

Privacy attack (membership inference, loss-threshold attack - Yeom et al. 2018):
  the attacker gets a flow and the model and guesses "was this flow in the training data?"
  from the model's loss on it. Attack AUC 0.5 = no leakage, 1.0 = full leakage.

Everything federated is honest: even feature scaling uses federated statistics (each
organisation sends only counts, sums and sums of squares, never rows).

Input : data/processed/stream.parquet, meta.json   (from Phase 1)
Output: data/processed/phase5/results.csv, rounds.csv, mia.csv, summary.json,
        phase5_report.png

Install: pip install torch --index-url https://download.pytorch.org/whl/cpu
         pip install opacus
Run    : python phase5_federated_privacy.py     (about 20-40 min on a laptop CPU)
"""
import copy
import json
import time
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------- config
DATA = Path("data/processed")
OUT = DATA / "phase5"
MAX_PER_ORG = 150_000   # training rows per organisation (CPU speed)
TEST_FRAC = 0.30
ROUNDS = 20             # federated rounds
LOCAL_EPOCHS = 1        # local epochs per round
CENTRAL_EPOCHS = 20     # same number of passes as the federated runs
BATCH = 512
LR = 1e-3
PROX_MU = 0.01          # FedProx strength
EPSILONS = [8.0, 4.0, 1.0]
DELTA = 1e-5
MAX_GRAD_NORM = 1.0     # DP-SGD per-sample clipping
MIA_SAMPLES = 10_000    # members and non-members per organisation for the attack
CONTROL_ROWS, CONTROL_EPOCHS = 1_000, 200  # positive control: an overfitted model the
                                           # attack SHOULD expose (proves the attack works)
THRESHOLD = 0.5
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(max(torch.get_num_threads(), 1))


# ------------------------------------------------------------------ model
class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
                                 nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X))).numpy()


def losses(model, X, y):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X))
        return nn.functional.binary_cross_entropy_with_logits(
            logits, torch.from_numpy(y.astype(np.float32)), reduction="none").numpy()


def evaluate(model, orgs):
    out = {}
    for name, o in orgs.items():
        p = predict(model, o["Xte"])
        out[f"f1_{name}"] = f1_score(o["yte"], p >= THRESHOLD) if o["yte"].sum() else np.nan
        out[f"auc_{name}"] = roc_auc_score(o["yte"], p) if 0 < o["yte"].mean() < 1 else np.nan
    out["f1_mean"] = float(np.nanmean([out[f"f1_{n}"] for n in orgs]))
    return out


# --------------------------------------------------------------- training
def loader(X, y, shuffle=True):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y.astype(np.float32)))
    return DataLoader(ds, batch_size=BATCH, shuffle=shuffle)


def train_epochs(model, dl, pos_weight, epochs, prox_ref=None):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    return run_epochs(model, opt, dl, pos_weight, epochs, prox_ref)


def run_epochs(model, opt, dl, pos_weight, epochs, prox_ref=None):
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            if len(xb) == 0:  # Poisson sampling (DP) can give an empty batch
                continue
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            if prox_ref is not None:  # FedProx: stay close to the global model
                loss = loss + PROX_MU / 2 * sum(((p - r) ** 2).sum() for p, r in
                                                zip(model.parameters(), prox_ref))
            loss.backward()
            opt.step()


def fedavg(states, weights):
    tot = sum(weights)
    return {k: sum(s[k] * (w / tot) for s, w in zip(states, weights)) for k in states[0]}


def federated(orgs, d, mode="fedavg", epsilon=None, log=None, label=""):
    """mode: fedavg | fedprox. epsilon: None = no DP, else DP-SGD on every client."""
    glob = MLP(d)
    clients = {}
    for name, o in orgs.items():
        m = MLP(d)
        dl = loader(o["Xtr"], o["ytr"])
        opt = torch.optim.Adam(m.parameters(), lr=LR)
        engine = None
        if epsilon is not None:
            from opacus import PrivacyEngine
            engine = PrivacyEngine(accountant="rdp")
            m, opt, dl = engine.make_private_with_epsilon(
                module=m, optimizer=opt, data_loader=dl, target_epsilon=epsilon,
                target_delta=DELTA, epochs=ROUNDS * LOCAL_EPOCHS,
                max_grad_norm=MAX_GRAD_NORM)
        clients[name] = {"model": m, "opt": opt, "dl": dl, "engine": engine,
                         "pw": o["pos_weight"], "n": len(o["ytr"])}
    for r in range(1, ROUNDS + 1):
        states, weights = [], []
        gsd = glob.state_dict()
        for name, c in clients.items():
            inner = c["model"]._module if c["engine"] else c["model"]
            inner.load_state_dict(gsd)
            ref = [p.detach().clone() for p in inner.parameters()] if mode == "fedprox" else None
            run_epochs(c["model"], c["opt"], c["dl"], c["pw"], LOCAL_EPOCHS, prox_ref=ref)
            states.append(copy.deepcopy(inner.state_dict()))
            weights.append(c["n"])
        glob.load_state_dict(fedavg(states, weights))
        if log is not None:
            log.append({"setting": label, "round": r, **evaluate(glob, orgs)})
        if r % 5 == 0:
            print(f"    round {r}/{ROUNDS}  mean F1 {evaluate(glob, orgs)['f1_mean']:.3f}")
    eps_spent = {n: round(c["engine"].get_epsilon(DELTA), 2)
                 for n, c in clients.items() if c["engine"]}
    return glob, eps_spent


# ------------------------------------------------------- membership attack
def mia_auc(model, orgs):
    """Loss-threshold attack: members have lower loss. Balanced by class so the attack
    cannot just exploit 'attacks are rarer than benign'."""
    aucs = {}
    rng = np.random.default_rng(SEED)
    for name, o in orgs.items():
        scores, member = [], []
        for cls in (0, 1):
            tr = np.where(o["ytr"] == cls)[0]
            te = np.where(o["yte"] == cls)[0]
            k = min(MIA_SAMPLES // 2, len(tr), len(te))
            if k < 50:
                continue
            a, b = rng.choice(tr, k, replace=False), rng.choice(te, k, replace=False)
            scores += list(-losses(model, o["Xtr"][a], o["ytr"][a]))
            scores += list(-losses(model, o["Xte"][b], o["yte"][b]))
            member += [1] * k + [0] * k
        aucs[f"mia_auc_{name}"] = roc_auc_score(member, scores) if member else np.nan
    aucs["mia_auc_mean"] = float(np.nanmean(list(aucs.values())))
    return aucs


# ------------------------------------------------------------------- main
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    feats = json.loads((DATA / "meta.json").read_text())["features"]
    df = pl.read_parquet(DATA / "stream.parquet")
    X_all = np.log1p(np.clip(df.select(feats).to_numpy().astype(np.float64), 0, None))
    y_all = df["label"].to_numpy().astype(int)
    seg = df["segment"].to_numpy()
    names = list(dict.fromkeys(seg))
    d = len(feats)

    # 1. Each organisation: private train/test split
    print(f"[1/6] {len(names)} organisations: {names}")
    orgs = {}
    for n in names:
        idx = np.where(seg == n)[0]
        tr, te = train_test_split(idx, test_size=TEST_FRAC, stratify=y_all[idx],
                                  random_state=SEED)
        if len(tr) > MAX_PER_ORG:
            tr, _ = train_test_split(tr, train_size=MAX_PER_ORG, stratify=y_all[tr],
                                     random_state=SEED)
        orgs[n] = {"tr": tr, "te": te}

    # Federated scaling: only (count, sum, sum of squares) leave each organisation
    cnt = sum(len(o["tr"]) for o in orgs.values())
    s1 = sum(X_all[o["tr"]].sum(0) for o in orgs.values())
    s2 = sum((X_all[o["tr"]] ** 2).sum(0) for o in orgs.values())
    mu = s1 / cnt
    sd = np.sqrt(np.maximum(s2 / cnt - mu ** 2, 1e-12))
    for n, o in orgs.items():
        o["Xtr"] = ((X_all[o["tr"]] - mu) / sd).astype(np.float32)
        o["Xte"] = ((X_all[o["te"]] - mu) / sd).astype(np.float32)
        o["ytr"], o["yte"] = y_all[o["tr"]], y_all[o["te"]]
        pos = max(int(o["ytr"].sum()), 1)
        o["pos_weight"] = float((len(o["ytr"]) - pos) / pos)
        print(f"  {n}: {len(o['ytr']):,} train / {len(o['yte']):,} test, "
              f"attack rate {o['ytr'].mean():.1%}")

    results, rounds, mia_rows, models = [], [], [], {}

    # 2. Local-only
    print("[2/6] Local-only models")
    for n, o in orgs.items():
        m = MLP(d)
        train_epochs(m, loader(o["Xtr"], o["ytr"]), o["pos_weight"], CENTRAL_EPOCHS)
        models[f"Local-{n}"] = m
        results.append({"setting": f"Local-{n}", "private": True, **evaluate(m, orgs)})

    # 3. Centralised (upper bound, not private)
    print("[3/6] Centralised (pooled data)")
    Xc = np.vstack([o["Xtr"] for o in orgs.values()])
    yc = np.concatenate([o["ytr"] for o in orgs.values()])
    pos = max(int(yc.sum()), 1)
    m = MLP(d)
    train_epochs(m, loader(Xc, yc), (len(yc) - pos) / pos, CENTRAL_EPOCHS)
    models["Centralised"] = m
    results.append({"setting": "Centralised", "private": False, **evaluate(m, orgs)})

    # 4. FedAvg / FedProx
    for i, mode in enumerate(["fedavg", "fedprox"]):
        label = "FedAvg" if mode == "fedavg" else "FedProx"
        print(f"[{4 + i}/6] {label}")
        g, _ = federated(orgs, d, mode=mode, log=rounds, label=label)
        models[label] = g
        results.append({"setting": label, "private": True, **evaluate(g, orgs)})

    # 6. FedAvg + DP at several privacy levels
    print("[6/6] FedAvg + differential privacy")
    for eps in EPSILONS:
        label = f"FedAvg+DP eps={eps:g}"
        print(f"  {label}")
        g, spent = federated(orgs, d, mode="fedavg", epsilon=eps, log=rounds, label=label)
        models[label] = g
        results.append({"setting": label, "private": True, "epsilon_target": eps,
                        **{f"epsilon_spent_{k}": v for k, v in spent.items()},
                        **evaluate(g, orgs)})

    print("[+] Positive control: deliberately overfitted model")
    ctrl_orgs = {}
    for n, o in orgs.items():
        k = np.random.default_rng(SEED).choice(len(o["ytr"]), min(CONTROL_ROWS, len(o["ytr"])),
                                               replace=False)
        ctrl_orgs[n] = {**o, "Xtr": o["Xtr"][k], "ytr": o["ytr"][k]}
    Xk = np.vstack([o["Xtr"] for o in ctrl_orgs.values()])
    yk = np.concatenate([o["ytr"] for o in ctrl_orgs.values()])
    ctrl = MLP(d)
    train_epochs(ctrl, loader(Xk, yk), 1.0, CONTROL_EPOCHS)
    results.append({"setting": "Overfit control", "private": False, **evaluate(ctrl, orgs)})

    print("[+] Membership-inference attack on every model")
    for s, m in models.items():
        mia_rows.append({"setting": s, **mia_auc(m, orgs)})
    mia_rows.append({"setting": "Overfit control", **mia_auc(ctrl, ctrl_orgs)})

    res = pd.DataFrame(results)
    mia = pd.DataFrame(mia_rows)
    res = res.merge(mia, on="setting", how="left")
    res.to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(rounds).to_csv(OUT / "rounds.csv", index=False)
    mia.to_csv(OUT / "mia.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(
        res.replace({np.nan: None}).to_dict("records"), indent=2, default=float))

    # ---------------- chart
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)
    a0 = fig.add_subplot(gs[0, :])
    order = res["setting"].tolist()
    x = np.arange(len(order))
    w = 0.8 / len(names)
    for j, n in enumerate(names):
        a0.bar(x + (j - (len(names) - 1) / 2) * w, res[f"f1_{n}"], w, label=f"tested on {n}")
    a0.plot(x, res["f1_mean"], "k_", ms=25, mew=2, label="mean")
    a0.set_xticks(x, order, rotation=15, fontsize=9)
    a0.set_ylim(0, 1.08)
    a0.set_ylabel("F1")
    a0.set_title("X-STACK NIDS - can organisations learn together without sharing data?")
    a0.legend(fontsize=9, ncol=len(names) + 1)

    a1 = fig.add_subplot(gs[1, 0])
    rd = pd.DataFrame(rounds)
    for s in rd["setting"].unique():
        r_ = rd[rd["setting"] == s]
        a1.plot(r_["round"], r_["f1_mean"], lw=1.5, label=s)
    cen = res.loc[res["setting"] == "Centralised", "f1_mean"].iloc[0]
    a1.axhline(cen, color="black", ls="--", lw=1, label="Centralised")
    a1.set_xlabel("Federated round")
    a1.set_ylabel("Mean F1 (both organisations)")
    a1.set_ylim(0, 1.05)
    a1.set_title("Convergence")
    a1.legend(fontsize=8)

    a2 = fig.add_subplot(gs[1, 1])
    dp = res[res["setting"].str.contains("DP")].copy()
    base = res[res["setting"] == "FedAvg"].iloc[0]
    xs = ["no DP"] + [f"eps={e:g}" for e in dp["epsilon_target"]]
    f1s = [base["f1_mean"]] + dp["f1_mean"].tolist()
    att = [base["mia_auc_mean"]] + dp["mia_auc_mean"].tolist()
    a2.plot(xs, f1s, "o-", color="#1b9e77", lw=2, label="Mean F1 (utility)")
    a2.plot(xs, att, "s-", color="crimson", lw=2, label="Attack AUC (leakage)")
    a2.axhline(0.5, color="crimson", ls=":", lw=1)
    a2.text(0, 0.51, "0.5 = attacker is guessing", fontsize=8, color="crimson")
    a2.set_ylim(0, 1.05)
    a2.set_xlabel("Stronger privacy  ->")
    a2.set_title("Privacy vs utility (FedAvg)")
    a2.legend(fontsize=8)
    a3 = fig.add_subplot(gs[1, 2])
    mm = res[["setting", "mia_auc_mean"]].dropna()
    cols_ = ["#999999" if s == "Overfit control" else "crimson" if s == "Centralised"
             else "#1b9e77" if "DP" in s else "#7570b3" for s in mm["setting"]]
    a3.barh(mm["setting"], mm["mia_auc_mean"], color=cols_)
    a3.axvline(0.5, color="black", ls=":", lw=1)
    for yv, v in enumerate(mm["mia_auc_mean"]):
        a3.text(v, yv, f" {v:.3f}", va="center", fontsize=8)
    a3.set_xlim(0.4, 1.0)
    a3.invert_yaxis()
    a3.tick_params(axis="y", labelsize=8)
    a3.set_xlabel("Membership-attack AUC (0.5 = no leakage)")
    a3.set_title("How much does each model leak?")
    plt.savefig(OUT / "phase5_report.png", dpi=150, bbox_inches="tight")

    print("\n=== Phase 5 summary ===")
    cols = ["setting", "private"] + [f"f1_{n}" for n in names] + ["f1_mean", "mia_auc_mean"]
    cols += [c for c in res if c.startswith("epsilon_spent")]
    print(res[cols].round(3).to_string(index=False))
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min -> {OUT}/")


if __name__ == "__main__":
    main()
