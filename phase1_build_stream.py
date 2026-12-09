"""
X-STACK NIDS - Phase 1: Build a time-ordered, multi-network NetFlow stream
and PROVE that concept drift exists before building any model.

Input : NetFlow v3 datasets (same 53 features + real timestamps) in data/raw/
Output: data/processed/stream.parquet   - cleaned stream (warmup + stream split)
        data/processed/meta.json        - features, segment sizes, settings
        data/processed/window_stats.csv - per-window attack rate, PSI drift, class mix
        data/processed/drift_report.png - 3-panel drift evidence chart

Install: pip install polars pyarrow numpy pandas matplotlib
Run    : python phase1_build_stream.py
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------- config
RAW = Path("data/raw")
OUT = Path("data/processed")

# Order = chronological collection year -> each segment is a new "network era"
SEGMENTS = [
    ("UNSW-NB15", ["NF-UNSW-NB15-v3"]),
    ("BoT-IoT", ["NF-BoT-IoT-v3"]),
    ("CSE-CIC-IDS2018", ["NF-CSE-CIC-IDS2018-v3", "NF-CICIDS2018-v3"]),
    ("ToN-IoT", ["NF-ToN-IoT-v3"]),
]
MAX_ROWS_PER_SEGMENT = 1_000_000  # time-preserving sample; raise if you have RAM
WARMUP_FRAC = 0.20                # first 20% of segment 1 = initial training data
WINDOW = 50_000                   # flows per drift-analysis window
PSI_ALERT = 0.25                  # industry rule of thumb: PSI > 0.25 = major shift
SEED = 42

TS_COL = "FLOW_START_MILLISECONDS"
# Identifiers and absolute times are dropped: IPs/ports cause shortcut learning
# (model memorises "this IP = attacker" instead of learning traffic behaviour).
DROP = {
    "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT",
    "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "DNS_QUERY_ID",
    "LABEL", "ATTACK", "DATASET", "SEGMENT",
}

# Harmonise attack names from 4 datasets into shared families.
# Order matters: first match wins (DDoS before DoS, Web before BruteForce).
FAMILY_RULES = [
    ("Benign", ["benign", "normal"]),
    ("DDoS", ["ddos"]),
    ("DoS", ["dos"]),
    ("WebAttack", ["xss", "sql", "injection", "web"]),
    ("BruteForce", ["brute", "password", "ftp", "ssh"]),
    ("Recon", ["recon", "scan", "fuzz", "analysis"]),
    ("Malware", ["bot", "backdoor", "ransom", "infilt", "mitm", "theft", "worm"]),
    ("Exploit", ["exploit", "shellcode", "generic"]),
]


# ---------------------------------------------------------------- helpers
def collect(lf: pl.LazyFrame) -> pl.DataFrame:
    try:
        return lf.collect(engine="streaming")
    except TypeError:  # older polars
        return lf.collect(streaming=True)


def find_file(stems):
    files = [p for p in RAW.rglob("*") if p.suffix.lower() in (".csv", ".parquet")]
    for stem in stems:
        for p in files:
            if stem.lower() in p.name.lower():
                return p
    return None


def scan(path: Path) -> pl.LazyFrame:
    if path.suffix.lower() == ".parquet":
        lf = pl.scan_parquet(path)
    else:
        lf = pl.scan_csv(path, infer_schema_length=100_000, ignore_errors=True)
    return lf.rename(lambda c: c.strip().upper())


def load_segment(name: str, path: Path) -> pl.DataFrame:
    lf = scan(path)
    n = collect(lf.select(pl.len())).item()
    frac = min(1.0, MAX_ROWS_PER_SEGMENT / n)
    thr = int(frac * 1_000_000)
    lf = (
        lf.with_row_index("_rid")
        .filter(pl.col("_rid").hash(SEED) % 1_000_000 < thr)  # deterministic sample
        .drop("_rid")
    )
    df = collect(lf)
    df = df.with_columns(pl.col(TS_COL).cast(pl.Int64, strict=False)).sort(TS_COL)
    print(f"  {name:<16} {n:>12,} flows -> kept {df.height:>10,} ({frac:.1%})")
    return df.with_columns(pl.lit(name).alias("segment"))


def family_expr(col: str) -> pl.Expr:
    s = pl.col(col).cast(pl.Utf8).str.to_lowercase()
    expr = pl.lit("Other")
    for fam, kws in reversed(FAMILY_RULES):
        expr = pl.when(s.str.contains("|".join(kws))).then(pl.lit(fam)).otherwise(expr)
    return expr


def psi_edges(ref: np.ndarray, bins: int = 10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return None
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def psi(ref_p: np.ndarray, x: np.ndarray, edges: np.ndarray) -> float:
    cur_p = np.histogram(x, edges)[0] / max(len(x), 1)
    r = np.clip(ref_p, 1e-6, None)
    c = np.clip(cur_p, 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


# ------------------------------------------------------------------- main
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Load each network segment (time-sorted)
    print("[1/5] Loading segments")
    frames = []
    for name, stems in SEGMENTS:
        path = find_file(stems)
        if path is None:
            print(f"  [skip] {name}: no file matching {stems} in {RAW}/")
            continue
        frames.append(load_segment(name, path))
    if not frames:
        sys.exit(f"No datasets found. Put the NetFlow v3 CSV/parquet files in {RAW}/")

    # 2. Align to the shared numeric feature space
    print("[2/5] Aligning features")
    shared = set.intersection(*[set(df.columns) for df in frames]) - DROP - {"segment"}
    features = sorted(shared)
    parts = []
    for df in frames:
        cols = df.columns
        parts.append(
            df.select(
                [pl.col(c).cast(pl.Float32, strict=False) for c in features]
                + [
                    pl.col(TS_COL).alias("ts"),
                    (pl.col("ATTACK").cast(pl.Utf8).str.strip_chars()
                     if "ATTACK" in cols else pl.lit("unknown")).alias("attack"),
                    (pl.col("LABEL").cast(pl.Int8, strict=False)
                     if "LABEL" in cols else pl.lit(None, dtype=pl.Int8)).alias("label"),
                    pl.col("segment"),
                ]
            )
        )
    data = pl.concat(parts, how="vertical")
    del frames, parts

    # 3. Clean + label harmonisation
    print("[3/5] Cleaning")
    data = data.with_columns(family_expr("attack").alias("family"))
    data = data.with_columns(
        pl.when(pl.col("label").is_null())
        .then((pl.col("family") != "Benign").cast(pl.Int8))
        .otherwise(pl.col("label"))
        .alias("label")
    )
    data = data.with_columns(
        [pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None)
         .fill_null(0).alias(c) for c in features]
    )
    stds = data.select([pl.col(c).std() for c in features]).row(0)
    dropped_const = [c for c, s in zip(features, stds) if not s]
    features = [c for c, s in zip(features, stds) if s]
    data = data.with_row_index("seq")

    first_seg = data["segment"][0]
    n_warm = int(data.filter(pl.col("segment") == first_seg).height * WARMUP_FRAC)
    data = data.with_columns(
        pl.when(pl.col("seq") < n_warm).then(pl.lit("warmup"))
        .otherwise(pl.lit("stream")).alias("split"),
        (pl.col("seq") // WINDOW).cast(pl.Int32).alias("window"),
    )
    keep = ["seq", "ts", "segment", "split", "window", "label", "family", "attack"]
    data = data.select(keep + features)
    data.write_parquet(OUT / "stream.parquet")
    print(f"  {data.height:,} flows | {len(features)} features | "
          f"{len(dropped_const)} constant features dropped")

    # 4. Drift evidence: PSI of every feature vs the warmup reference, per window
    print("[4/5] Measuring drift")
    X = data.select(features).to_numpy()
    y = data["label"].to_numpy()
    seg = data["segment"].to_numpy()
    win = data["window"].to_numpy()
    ref = X[:n_warm]
    refs = {}
    for j, f in enumerate(features):
        e = psi_edges(ref[:, j])
        if e is not None:
            refs[j] = (e, np.histogram(ref[:, j], e)[0] / len(ref))

    rows = []
    n_win = int(win.max()) + 1
    for w in range(n_win):
        lo, hi = w * WINDOW, min((w + 1) * WINDOW, len(X))
        scores = {features[j]: psi(rp, X[lo:hi, j], e) for j, (e, rp) in refs.items()}
        top = max(scores, key=scores.get)
        vals = np.array(list(scores.values()))
        rows.append({
            "window": w,
            "segment": pd.Series(seg[lo:hi]).mode()[0],
            "n_flows": hi - lo,
            "attack_rate": float(y[lo:hi].mean()),
            "mean_psi": float(vals.mean()),
            "share_features_psi_alert": float((vals > PSI_ALERT).mean()),
            "top_drift_feature": top,
            "top_drift_psi": scores[top],
        })
    stats = pd.DataFrame(rows)
    fam = pd.crosstab(data["window"].to_numpy(), data["family"].to_numpy(),
                      normalize="index")
    stats = stats.join(fam.add_prefix("share_"), on="window")
    stats.to_csv(OUT / "window_stats.csv", index=False)

    # 5. Report
    print("[5/5] Plotting")
    bounds = stats.index[stats["segment"].ne(stats["segment"].shift())].tolist()
    fig, ax = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    ax[0].plot(stats["window"], stats["attack_rate"], color="crimson")
    ax[0].set_ylabel("Attack rate")
    ax[0].set_title(f"X-STACK NIDS - drift evidence across {len(bounds)} network eras")
    ax[1].plot(stats["window"], stats["mean_psi"], color="navy", label="Mean PSI")
    ax[1].plot(stats["window"], stats["share_features_psi_alert"],
               color="orange", label=f"Share of features PSI>{PSI_ALERT}")
    ax[1].axhline(PSI_ALERT, ls="--", color="grey", lw=1)
    ax[1].set_ylabel("Feature drift")
    ax[1].legend(loc="upper left")
    ax[2].stackplot(fam.index, fam.T.values, labels=fam.columns, alpha=0.85)
    ax[2].set_ylabel("Class mix")
    ax[2].set_xlabel(f"Window ({WINDOW:,} flows each)")
    ax[2].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    for a in ax:
        for b in bounds:
            a.axvline(stats.loc[b, "window"], color="black", ls=":", lw=1)
    for b in bounds:
        ax[0].text(stats.loc[b, "window"] + 0.3, 0.92, stats.loc[b, "segment"],
                   fontsize=9, fontweight="bold",
                   transform=ax[0].get_xaxis_transform())
    fig.subplots_adjust(left=0.07, right=0.86, hspace=0.25)
    plt.savefig(OUT / "drift_report.png", dpi=150)

    meta = {
        "features": features,
        "dropped_constant": dropped_const,
        "segments": data.group_by("segment", maintain_order=True).len()
                        .to_pandas().set_index("segment")["len"].to_dict(),
        "family_counts": data["family"].value_counts().to_pandas()
                             .set_index("family")["count"].to_dict(),
        "n_warmup": n_warm,
        "window": WINDOW,
        "psi_alert": PSI_ALERT,
        "max_rows_per_segment": MAX_ROWS_PER_SEGMENT,
        "seed": SEED,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, default=int))

    stream = stats[stats["window"] * WINDOW >= n_warm]
    print("\n=== Drift summary ===")
    print(f"Windows analysed          : {len(stats)}")
    print(f"Windows with mean PSI>{PSI_ALERT}: "
          f"{(stream['mean_psi'] > PSI_ALERT).sum()} / {len(stream)} stream windows")
    print("Mean PSI per network era  :")
    print(stats.groupby("segment", sort=False)["mean_psi"].mean().round(3).to_string())
    print("Most-drifting features    :")
    print(stats["top_drift_feature"].value_counts().head(5).to_string())
    print(f"\nDone in {time.time() - t0:.0f}s -> {OUT}/")


if __name__ == "__main__":
    main()
