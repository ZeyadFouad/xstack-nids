"""
X-STACK NIDS - live replay dashboard (Phase 6).

Replays the saved results of Phases 2-5 - nothing is retrained, so it starts instantly:
  Replay      a two-channel chart recorder: drift (channel 1) and F1 (channel 2) drawn
              batch by batch, with event marks, the SHAP "why", and an incident notebook
  Strategies  how each adaptation strategy did after the drift, and at what cost
  Federated   organisations learning together, privacy vs utility, the membership attack

Run (from ~/xstack-nids):
  pip install streamlit plotly
  streamlit run dashboard.py
Then open http://localhost:8501
  ?t=420    open at batch 420          ?story=1   start story mode straight away

Reads data/processed/ when it exists (your machine), otherwise results/ (the small copy
of the result files that is committed to GitHub for the public version).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path("data/processed")
if not (DATA / "phase4" / "batch_counts.csv").exists():
    DATA = Path("results")  # public deployment: small copies of the result files
DESK, SHEET = "#E6EBE9", "#F3F5F1"            # desk behind the paper, the chart paper itself
GRID, GRID_MINOR = "#C9D6CF", "#DFE7E2"       # printed millimetre grid, faint green-grey
INK, BLUE, RED, AMBER, PENCIL = "#23303A", "#1F5FAD", "#B8322A", "#B7800A", "#98A39F"
FONT = "Barlow Semi Condensed, Barlow, Arial Narrow, sans-serif"
ROLL = 10
HOLD = 4.5   # seconds story mode pauses on each moment
NICE = {"label-free vote": "Traffic changed. 2 of 3 label-free detectors agree",
        "delayed labels (PH)": "Error rate rose on the labels that just arrived",
        "F1 guard": "F1 fell below 0.6 on labelled traffic"}

st.set_page_config(page_title="X-STACK NIDS", page_icon="〰", layout="wide")
_CSS = f"""
<meta name="color-scheme" content="only light">
<link href="https://fonts.googleapis.com/css2?family=Barlow+Semi+Condensed:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  /* a light-only design: stop browsers' automatic dark mode from inverting the chart paper */
  :root, html, body {{ color-scheme: only light !important; }}
  html, body, [class*="st-"], .stMarkdown, .stTabs, button, input, label, textarea {{
    font-family: {FONT} !important; }}
  .stMarkdown, .stMarkdown p, h1, h2, h3, h4, label {{ color: {INK}; }}
  [data-testid="stIconMaterial"], .material-symbols-rounded, .material-icons,
  span[translate="no"] {{ font-family: "Material Symbols Rounded" !important; }}
  header[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer,
  [data-testid="stHeaderActionElements"] {{
    display: none !important; }}
  .block-container {{ padding-top: 2rem; max-width: 1380px; }}
  /* always light paper, even when a viewer's browser is in dark mode */
  .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    background: {DESK} !important; color: {INK} !important; }}
  .stApp p, .stApp label, .stApp span, .stApp div[data-testid="stMarkdownContainer"] {{
    color: {INK}; }}
  [data-testid="stSelectbox"] [role="group"] * {{ color: {INK} !important; }}
  [data-baseweb="popover"] ul, [data-baseweb="popover"] li {{ background: {SHEET} !important;
    color: {INK} !important; }}
  .stButton button[kind="primary"] * {{ color: {SHEET} !important; }}
  [data-baseweb="tab-highlight"] {{ background: {INK} !important; }}
  /* result tables, typeset like a lab notebook table */
  table.lab {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums;
               background: {SHEET}; border: 1px solid {GRID}; margin: .4rem 0 .8rem 0; }}
  table.lab th {{ text-align: right; font-weight: 600; padding: .45rem .7rem;
                  border-bottom: 1.5px solid {INK}; color: {INK}; }}
  table.lab td {{ text-align: right; padding: .38rem .7rem; border-bottom: 1px solid {GRID_MINOR};
                  color: {INK}; }}
  table.lab th:first-child, table.lab td:first-child {{ text-align: left; }}

  /* instrument plate */
  .plate {{ display: flex; align-items: baseline; gap: 1.4rem; flex-wrap: wrap;
            border-bottom: 3px double {INK}; padding-bottom: .5rem; margin-bottom: .9rem; }}
  .plate h1 {{ font-size: 2.6rem; font-weight: 700; margin: 0; padding: 0;
               letter-spacing: .02em; }}
  .plate p {{ font-size: 1.12rem; margin: 0; max-width: 64ch; line-height: 1.35; }}

  /* square, panel-style controls */
  .stButton button, [data-baseweb="select"] > div, .stTabs [role="tab"] {{
    border-radius: 0 !important; }}
  .stButton button {{ border: 1.5px solid {INK} !important; font-weight: 600;
                      letter-spacing: .02em; }}
  .stButton button[kind="primary"] {{ background: {INK} !important; color: {SHEET} !important; }}
  .stButton button[kind="secondary"] {{ background: transparent !important; color: {INK} !important; }}
  .stTabs [role="tab"] {{ font-size: 1.05rem; }}
  [data-testid="stSelectbox"] [role="group"] {{ border-radius: 0 !important;
    background: transparent !important; border: 1.5px solid {INK} !important; }}
  /* slider as a recorder pen: thin ink line, square marker, no repeated min/max labels */
  [data-testid="stSlider"] div:has(> div > input) {{ border-radius: 0 !important;
    width: 8px !important; height: 18px !important; box-shadow: none !important; }}
  [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"],
  [data-testid="stSliderTickBar"] {{ display: none !important; }}
  [data-testid="stSliderThumbValue"] {{ font-variant-numeric: tabular-nums; color: {INK} !important; }}

  .cap {{ font-size: .98rem; color: #4E5E5A; margin: .2rem 0 -.2rem 0; }}
  /* no dimming while the replay redraws: Streamlit fades "stale" elements on every step */
  [data-stale="true"], [data-stale="true"] * {{ opacity: 1 !important; transition: none !important;
    filter: none !important; }}

  /* incident notebook: batch numbers sit behind a red margin rule */
  .nb {{ background: {SHEET}; border: 1px solid {GRID}; padding: .3rem .8rem .5rem 0;
         font-variant-numeric: tabular-nums; }}
  .nb .row {{ display: grid; grid-template-columns: 4.4rem 1fr; }}
  .nb .n {{ text-align: right; padding: .32rem .7rem .32rem 0; border-right: 2px solid {RED};
            color: #4E5E5A; }}
  .nb .t {{ padding: .32rem 0 .32rem .8rem; border-bottom: 1px solid {GRID_MINOR}; }}
  .nb .drift {{ color: {RED}; }} .nb .adapt {{ color: {AMBER}; }}
  .nb .ok {{ color: {BLUE}; }} .nb .truth {{ font-style: italic; }}
  .quiet {{ color: #4E5E5A; }}
  .slip {{ border-left: 4px solid {INK}; background: {SHEET}; padding: .55rem 1.1rem;
           margin: .2rem 0 .5rem 0; min-height: 4.3rem; }}
  .slip .k {{ color: #4E5E5A; font-size: .95rem; font-variant-numeric: tabular-nums; }}
  .slip .c {{ font-size: 1.38rem; line-height: 1.3; max-width: 84ch; }}

  /* readout printed under the strip */
  .readout {{ display: flex; gap: 2.6rem; flex-wrap: wrap; font-variant-numeric: tabular-nums;
              border-top: 1.5px solid {INK}; padding-top: .55rem; margin: .2rem 0 1.6rem 0; }}
  .readout div {{ font-size: .98rem; }}
  .readout b {{ display: block; font-size: 1.65rem; font-weight: 600; line-height: 1.05; }}
</style>"""
# blank lines would end Streamlit's HTML block and print the CSS as text
st.markdown("\n".join(l for l in _CSS.splitlines() if l.strip()), unsafe_allow_html=True)


# ------------------------------------------------------------------ data
def read_json(p):
    return json.loads(p.read_text()) if p.exists() else None


def read_csv(p):
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load():
    p3, p4, p5 = DATA / "phase3", DATA / "phase4", DATA / "phase5"
    return {"scores": read_csv(p3 / "batch_scores.csv"), "p3": read_json(p3 / "summary.json"),
            "shap": read_csv(p3 / "shap_shift.csv"), "counts": read_csv(p4 / "batch_counts.csv"),
            "log": read_csv(p4 / "retrain_log.csv"), "strat": read_csv(p4 / "strategy_summary.csv"),
            "p4": read_json(p4 / "summary.json"), "fed": read_csv(p5 / "results.csv")}


def rolling_f1(c):
    arr = c[["tp", "fp", "fn"]].to_numpy()
    cs = np.vstack([np.zeros((1, 3)), np.cumsum(arr, 0)])
    w = cs[ROLL:] - cs[:-ROLL]
    tp, fp, fn = w[:, 0], w[:, 1], w[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(tp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
    return np.r_[np.full(ROLL - 1, np.nan), f]


def pooled_f1(c):
    tp, fp, fn = c["tp"].sum(), c["fp"].sum(), c["fn"].sum()
    return 2 * tp / (2 * tp + fp + fn) if tp + fn else float("nan")


def graph_paper(fig, h):
    fig.update_layout(height=h, margin=dict(l=70, r=24, t=14, b=40), paper_bgcolor=DESK,
                      plot_bgcolor=SHEET, font=dict(family=FONT, color=INK, size=14),
                      showlegend=False, hovermode="x unified",
                      hoverlabel=dict(bgcolor=SHEET, font_family=FONT))
    for upd in (fig.update_xaxes, fig.update_yaxes):
        upd(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=INK,
            minor=dict(showgrid=True, gridcolor=GRID_MINOR), mirror=True,
            ticks="outside", tickcolor=INK)
    return fig


def hatched(colors, shapes="/"):  # pen-plotter hatching instead of flat fills
    return dict(color=SHEET, line=dict(color=INK, width=1.2),
                pattern=dict(shape=shapes, fgcolor=colors, bgcolor=SHEET, size=7, solidity=0.4))


NOCHROME = {"displayModeBar": False}


def lab_table(df):
    """Render a table as plain HTML so it follows the design in any browser theme."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "–" if np.isnan(v) else f"{v:g}" if abs(v) >= 100 else f"{v:.3f}".rstrip("0").rstrip(".")
        return "–" if v is None or v == "–" else str(v)
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in row) + "</tr>"
                   for row in df.itertuples(index=False))
    st.markdown(f"<table class='lab'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>",
                unsafe_allow_html=True)

d = load()
missing = [k for k, v in {"Phase 3": d["scores"], "Phase 4": d["counts"]}.items() if v is None]
if missing:
    st.markdown("<div class='plate'><h1>X-STACK NIDS</h1></div>", unsafe_allow_html=True)
    st.error(f"No saved results from {' and '.join(missing)} in {DATA}/. Run those phases "
             "from the project folder, then reload this page.")
    st.stop()

scores, counts, log = d["scores"], d["counts"], d["log"]
strategies = list(dict.fromkeys(counts["strategy"]))
n_b = int(counts["batch"].max()) + 1
batch_size = (d["p4"] or {}).get("batch_size", 2000)
boundary = (d["p4"] or {}).get("drift_batch", n_b)
segs = list(dict.fromkeys(scores["segment"]))
home, new = segs[0], (segs[1] if len(segs) > 1 else "")
thr_shap = (d["p3"] or {}).get("thresholds", {}).get("SHAP-drift", 1.0)
shap_ratio = (scores["SHAP-drift"] / thr_shap).clip(lower=1e-2).to_numpy()[:n_b]

st.markdown(f"<div class='plate'><h1>X-STACK NIDS</h1><p>{n_b * batch_size:,} real network "
            f"flows, replayed. At batch {boundary} the traffic switches from {home} to {new}. "
            "Channel 1 records how far the model's reasoning has drifted; channel 2 records how "
            "well it still catches attacks.</p></div>", unsafe_allow_html=True)

tab_replay, tab_strat, tab_fed = st.tabs(["Replay", "Strategies", "Federated learning"])

# ------------------------------------------------------------------ replay
with tab_replay:
    ss = st.session_state
    qp = st.query_params
    # open on the complete run, unless ?t= asks for a batch
    ss.setdefault("cursor", min(int(qp["t"]), n_b - 1) if "t" in qp else n_b - 1)
    ss.setdefault("playing", False)
    ss.setdefault("story", False)
    ss.setdefault("stop_i", 0)
    ss.setdefault("hold_until", 0.0)

    def start_story():
        ss.update(story=True, playing=True, cursor=0, stop_i=0, hold_until=0.0)

    if qp.get("story") == "1" and not ss.get("story_auto"):
        ss.story_auto = True
        start_story()
    c1, c2, c3, c4, c5 = st.columns([2.1, 1.8, 1, 1, 1], vertical_alignment="bottom")
    default = strategies.index("Incremental") if "Incremental" in strategies else 0
    strat = c1.selectbox("Repair strategy", strategies, index=default)
    speed = c2.slider("Chart speed (batches per step)", 1, 25, 6)
    if c3.button("Pause" if ss.playing else "Play", width="stretch", type="primary"):
        if not ss.playing and (ss.cursor >= n_b - 1 or not ss.story):
            ss.story = False
        if not ss.playing and ss.cursor >= n_b - 1:
            ss.cursor = 0
        ss.playing = not ss.playing
        st.rerun()
    if c4.button("Tell the story", width="stretch",
                 help="Plays the run and stops at each key moment with a short explanation"):
        start_story()
        st.rerun()
    if c5.button("Rewind", width="stretch"):
        ss.update(cursor=0, playing=False, story=False, stop_i=0)
        st.rerun()
    if not ss.playing:
        ss.cursor = st.slider("Batch", 0, n_b - 1, ss.cursor, label_visibility="collapsed")

    cs = counts[counts["strategy"] == strat].sort_values("batch").reset_index(drop=True)
    static = counts[counts["strategy"] == "Static"].sort_values("batch").reset_index(drop=True)
    f1_s, f1_static = rolling_f1(cs), rolling_f1(static)
    lg = log[log["strategy"] == strat] if log is not None and len(log) else pd.DataFrame()
    alarms = lg[lg["event"] == "alarm"] if len(lg) else pd.DataFrame(columns=["batch"])
    adapts = lg[lg["event"] == "adapt"] if len(lg) else pd.DataFrame(columns=["batch"])

    label_delay = (d["p4"] or {}).get("label_delay_batches", 5)
    no_attack = np.isnan(f1_s)  # no attacks in the rolling window: nothing to score
    gaps, j = [], ROLL - 1  # the first ROLL-1 batches are only the window filling up
    while j < n_b:
        if no_attack[j]:
            k = j
            while k + 1 < n_b and no_attack[k + 1]:
                k += 1
            if k - j + 1 >= 8:
                gaps.append((j, k))
            j = k + 1
        else:
            j += 1

    def story_stops():
        f = lambda v: "0.00" if np.isnan(v) else f"{v:.2f}"
        stops = [(max(boundary - 60, 0),
                  f"The model was trained on {home} traffic, and there it works: F1 "
                  f"{pooled_f1(cs[cs['batch'] < boundary]):.3f}.")]
        stops.append((boundary, f"Batch {boundary}. The traffic switches to {new}. The same "
                      "model stops catching attacks."))
        post_al = alarms[alarms["batch"] >= boundary]["batch"]
        a1 = int(post_al.min()) if len(post_al) else None
        if a1 is not None:
            n_lag = a1 - boundary
            lag = ("in the same batch" if n_lag == 0 else
                   "1 batch later" if n_lag == 1 else f"{n_lag} batches later")
            stops.append((a1, f"Batch {a1}. Drift confirmed {lag}, by detectors that need no "
                          "attack labels."))
            if d["shap"] is not None and len(d["shap"]):
                top = d["shap"].iloc[0]
                why = (f"Why: on {home} the model leaned on {top['feature']}. On {new} that "
                       f"signal {'lost' if top['change'] < 0 else 'gained'} "
                       f"{abs(top['change']) * 100:.0f} points of its attention.")
                if "TTL" in str(top["feature"]).upper():
                    why += " TTL is a suspected artifact of the lab that recorded the data."
                stops.append((a1 + 2, why))
        post_ad = adapts[adapts["batch"] >= boundary]["batch"]
        if len(post_ad):
            r1 = int(post_ad.min())
            stops.append((r1, f"Batch {r1}. First repair. But early {new} traffic has few "
                          f"attacks, and labels arrive {label_delay * batch_size:,} flows late, "
                          "so there is little to learn from yet."))
        rec = crash = None
        low = False
        for j in range(boundary, n_b):
            v = f1_s[j]
            if np.isnan(v):
                continue
            if rec is None:
                low = low or v < 0.5
                if v >= 0.8 and low:
                    rec = j
            elif crash is None and v < 0.5:
                crash = j
            elif crash is not None and v >= 0.8:
                stops.append((crash, f"Batch {crash}. A new kind of attack appears and "
                              "detection drops again."))
                stops.append((j, f"Batch {j}. Repaired again, {j - crash} batches later."))
                break
        if rec is not None:
            stops.append((rec, f"Batch {rec}. Recovered: F1 {f(f1_s[rec])}. The model that never "
                          f"repairs itself is still at {f(f1_static[rec])}."))
        n_new = pooled_f1(cs[cs["batch"] >= boundary])
        s_new = pooled_f1(static[static["batch"] >= boundary])
        stops.append((n_b - 1, f"End of the run. F1 on {new}: {f(n_new)} with {strat.lower()} "
                      f"repairs, {f(s_new)} without."))
        stops.sort(key=lambda e: e[0])
        out, last = [], -1
        for b, c in stops:  # one stop per batch, in order
            b = max(b, last + 1)
            out.append((min(b, n_b - 1), c))
            last = b
        return out

    stops = story_stops()

    def events_until(t):
        ev = [(boundary, "truth", f"The network actually changes to {new}")] if t >= boundary else []
        for _, r in alarms[alarms["batch"] <= t].iterrows():
            ev.append((int(r["batch"]), "drift", NICE.get(r.get("source"), "Drift alarm")))
        for _, r in adapts[adapts["batch"] <= t].iterrows():
            ev.append((int(r["batch"]), "adapt", f"Repaired ({strat.lower()}): "
                       f"{r['seconds']:.1f} s on {int(r['train_rows']):,} labelled flows"))
        low = False
        for j in range(boundary, t + 1):
            v = f1_s[j]
            if np.isnan(v):
                continue
            if v < 0.5:
                low = True
            elif v >= 0.8 and low:
                ev.append((j, "ok", f"Detection back above F1 0.8 ({v:.2f})"))
                low = False
        return sorted(ev, key=lambda e: e[0], reverse=True)

    def recorder(t):
        """The two-channel strip as one inline SVG. Streamlit rebuilds a Plotly chart from
        scratch on every update, which blinks during playback; an SVG swaps in one step."""
        W, H, L, R, T, B, GAP = 1400, 470, 80, 24, 28, 46, 26
        pw, ph = W - L - R, (H - T - B - GAP) / 2
        y2o = T + ph + GAP
        top = float(np.log10(max(shap_ratio.max(), 10)) + 0.25)
        X = lambda b: L + b / max(n_b - 1, 1) * pw
        Y1 = lambda v: T + (top - np.log10(max(v, 1e-2))) / (top + 2) * ph
        Y2 = lambda v: y2o + (1.05 - v) / 1.08 * ph
        esc = lambda x: str(x).replace("&", "&amp;").replace("<", "&lt;")
        o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" '
             f'aria-label="Drift and F1 over the stream, up to batch {t}" '
             f'style="display:block;font-family:{FONT};background:{DESK}">']
        # chart paper and printed grid
        for y0 in (T, y2o):
            o.append(f'<rect x="{L}" y="{y0}" width="{pw}" height="{ph}" fill="{SHEET}"/>')
        for b in range(0, n_b, 10):
            c = GRID if b % 50 == 0 else GRID_MINOR
            for y0 in (T, y2o):
                o.append(f'<line x1="{X(b):.1f}" x2="{X(b):.1f}" y1="{y0}" y2="{y0 + ph:.1f}" '
                         f'stroke="{c}" stroke-width="1"/>')
        for v in (0.01, 0.1, 1, 10, 100, 1000):
            if np.log10(v) <= top:
                y = Y1(v)
                o.append(f'<line x1="{L}" x2="{L + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>')
                o.append(f'<text x="{L - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="13" '
                         f'fill="{INK}">{v:g}</text>')
        for k in range(0, 21):
            v = k * 0.05
            y = Y2(v)
            major = k % 5 == 0
            o.append(f'<line x1="{L}" x2="{L + pw}" y1="{y:.1f}" y2="{y:.1f}" '
                     f'stroke="{GRID if major else GRID_MINOR}"/>')
            if major:
                o.append(f'<text x="{L - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="13" '
                         f'fill="{INK}">{v:g}</text>')
        # no-attack stretches, shaded on channel 2
        for a, b in gaps:
            if a > t:
                continue
            x0, x1 = X(a - 0.5), X(min(b, t) + 0.5)
            o.append(f'<rect x="{x0:.1f}" y="{y2o}" width="{x1 - x0:.1f}" height="{ph}" '
                     f'fill="rgba(152,163,159,0.18)"/>')
            if b - a >= 40 and t >= a + 30:
                cx = (x0 + x1) / 2
                o.append(f'<text x="{cx:.1f}" y="{y2o + ph * 0.42:.1f}" text-anchor="middle" '
                         f'font-size="13" fill="#4E5E5A">no attacks here,</text>'
                         f'<text x="{cx:.1f}" y="{y2o + ph * 0.42 + 17:.1f}" text-anchor="middle" '
                         f'font-size="13" fill="#4E5E5A">nothing to score</text>')
        # alarm level on channel 1
        ya = Y1(1)
        o.append(f'<line x1="{L}" x2="{L + pw}" y1="{ya:.1f}" y2="{ya:.1f}" stroke="{RED}" '
                 f'stroke-width="1.2" stroke-dasharray="3 4"/>')
        o.append(f'<text x="{L + pw - 6}" y="{ya - 6:.1f}" text-anchor="end" font-size="13" '
                 f'fill="{RED}">alarm level</text>')

        def path(xs, ys, color, width, dash=""):
            pts, segs = [], []
            for xv, yv in zip(xs, ys):
                if yv is None:
                    if len(pts) > 1:
                        segs.append(pts)
                    pts = []
                else:
                    pts.append(f"{xv:.1f},{yv:.1f}")
            if len(pts) > 1:
                segs.append(pts)
            d = f' stroke-dasharray="{dash}"' if dash else ""
            return "".join(f'<polyline points="{" ".join(sg)}" fill="none" stroke="{color}" '
                           f'stroke-width="{width}" stroke-linejoin="round"{d}/>' for sg in segs)

        bs = range(0, t + 1)
        o.append(path([X(b) for b in bs], [Y1(shap_ratio[b]) for b in bs], INK, 1.5))
        f2 = lambda arr: [None if np.isnan(arr[b]) else Y2(arr[b]) for b in bs]
        o.append(path([X(b) for b in bs], f2(f1_static), PENCIL, 1.4, "2 4"))
        o.append(path([X(b) for b in bs], f2(f1_s), BLUE, 2.4))
        # event pens in the margins
        for b in alarms[alarms["batch"] <= t]["batch"]:
            o.append(f'<line x1="{X(b):.1f}" x2="{X(b):.1f}" y1="{T}" y2="{T + ph * 0.14:.1f}" '
                     f'stroke="{RED}" stroke-width="2.6"/>')
        for b in adapts[adapts["batch"] <= t]["batch"]:
            o.append(f'<line x1="{X(b):.1f}" x2="{X(b):.1f}" y1="{y2o + ph * 0.86:.1f}" '
                     f'y2="{y2o + ph}" stroke="{AMBER}" stroke-width="2.6"/>')
        if t >= boundary:  # the real change, across both channels
            xb = X(boundary)
            o.append(f'<line x1="{xb:.1f}" x2="{xb:.1f}" y1="{T}" y2="{y2o + ph}" stroke="{INK}" '
                     f'stroke-width="1.3" stroke-dasharray="6 5"/>')
            o.append(f'<text x="{xb + 4:.1f}" y="{T - 8}" font-size="14" fill="{INK}">'
                     f'{esc(new)} begins</text>')
        # pen tips
        if t > 0:
            o.append(f'<circle cx="{X(t):.1f}" cy="{Y1(shap_ratio[t]):.1f}" r="4" fill="{INK}"/>')
            ok = np.where(~np.isnan(f1_s[:t + 1]))[0]
            if len(ok):
                j = int(ok[-1])
                o.append(f'<circle cx="{X(j):.1f}" cy="{Y2(f1_s[j]):.1f}" r="4.5" fill="{BLUE}"/>')
        # frames, axes and labels
        for y0 in (T, y2o):
            o.append(f'<rect x="{L}" y="{y0}" width="{pw}" height="{ph}" fill="none" '
                     f'stroke="{INK}" stroke-width="1.2"/>')
        for b in range(0, n_b, 50):
            o.append(f'<text x="{X(b):.1f}" y="{y2o + ph + 18:.1f}" text-anchor="middle" '
                     f'font-size="13" fill="{INK}">{b}</text>')
        o.append(f'<text x="{L + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" font-size="15" '
                 f'fill="{INK}">batch  ({batch_size:,} flows each)</text>')
        for y0, lab in ((T, "ch 1  drift"), (y2o, "ch 2  F1")):
            cy = y0 + ph / 2
            o.append(f'<text x="22" y="{cy:.1f}" transform="rotate(-90 22 {cy:.1f})" '
                     f'text-anchor="middle" font-size="15" fill="#4E5E5A">{lab}</text>')
        o.append("</svg>")
        return "".join(o)

    def live():
        t = ss.cursor
        if ss.story and ss.stop_i > 0:
            i = min(ss.stop_i, len(stops))
            st.markdown(f"<div class='slip'><div class='k'>{i} of {len(stops)}</div>"
                        f"<div class='c'>{stops[i - 1][1]}</div></div>", unsafe_allow_html=True)
        elif ss.story:
            st.markdown("<div class='slip'><div class='k'>Story</div><div class='c'>Watch the "
                        f"model on its home network, {home}.</div></div>", unsafe_allow_html=True)
        st.markdown("<p class='cap'>Red pen: drift alarm. Amber pen: repair. Dotted pencil on "
                    "channel 2: the same model if it never repairs itself. Shaded: no attacks "
                    "to score.</p>", unsafe_allow_html=True)
        st.markdown(f"<div class='rec'>{recorder(t)}</div>", unsafe_allow_html=True)

        sofar = cs[cs["batch"] <= t]
        fmt = lambda v: "–" if np.isnan(v) else f"{v:.3f}"
        h_f1 = pooled_f1(sofar[sofar["batch"] < boundary])
        n_f1 = pooled_f1(sofar[sofar["batch"] >= boundary]) if t >= boundary else float("nan")
        st_f1 = pooled_f1(static[(static["batch"] >= boundary) & (static["batch"] <= t)]) \
            if t >= boundary else float("nan")
        n_al = int((alarms["batch"] <= t).sum()) if len(alarms) else 0
        n_early = int(((adapts["batch"] <= t) & (adapts["batch"] < boundary)).sum()) \
            if len(adapts) else 0
        cells = [(t, f"batch of {n_b - 1}"), (fmt(h_f1), f"F1 on {home}"),
                 (fmt(n_f1), f"F1 on {new}, {strat.lower()}"),
                 (fmt(st_f1), f"F1 on {new}, never repaired"), (n_al, "drift alarms"),
                 (n_early, "repairs before the real change")]
        st.markdown("<div class='readout'>" + "".join(f"<div><b>{v}</b>{k}</div>"
                                                       for v, k in cells) + "</div>",
                    unsafe_allow_html=True)

        left, right = st.columns([1.1, 1], gap="large")
        with left:
            st.markdown("#### Why it drifted")
            post = alarms[alarms["batch"] >= boundary]["batch"].min() if len(alarms) else np.nan
            if d["shap"] is None or pd.isna(post) or t < post:
                st.markdown("<p class='quiet'>No drift confirmed yet. The model still reasons "
                            "the way it did on its home network.</p>", unsafe_allow_html=True)
            else:
                sh = d["shap"].head(8).iloc[::-1]
                h = go.Figure(go.Bar(
                    x=sh["change"], y=sh["feature"], orientation="h",
                    marker=hatched([BLUE if v > 0 else RED for v in sh["change"]],
                                   ["/" if v > 0 else "\\" for v in sh["change"]]),
                    hovertemplate="%{x:+.3f} of the model's attention<extra></extra>"))
                h.add_vline(x=0, line=dict(color=INK, width=1.2))
                graph_paper(h, 320)
                h.update_layout(margin=dict(l=190, r=20, t=10, b=46))
                h.update_xaxes(title_text="change in share of the model's attention")
                h.update_yaxes(showgrid=False)
                st.plotly_chart(h, width="stretch", config=NOCHROME, theme=None)
                top = d["shap"].iloc[0]
                st.markdown(f"<p class='quiet'>On {home} the model leaned on "
                            f"<b>{top['feature']}</b>. On {new} that signal "
                            f"{'lost' if top['change'] < 0 else 'gained'} "
                            f"{abs(top['change']) * 100:.0f} points of its attention.</p>",
                            unsafe_allow_html=True)
        with right:
            st.markdown("#### Incident notebook")
            ev = events_until(t)
            if not ev:
                body = ("<div class='row'><span class='n'></span><span class='t quiet'>Nothing "
                        "to report yet. Alarms and repairs are written here as they happen."
                        "</span></div>")
            else:
                body = "".join(f"<div class='row'><span class='n'>{b}</span>"
                               f"<span class='t {k}'>{txt}</span></div>" for b, k, txt in ev[:11])
            st.markdown(f"<div class='nb'>{body}</div>", unsafe_allow_html=True)

        if ss.playing:
            now = time.time()
            if ss.story:
                done = ss.stop_i >= len(stops)
                if now >= ss.hold_until and not done:
                    nxt = stops[ss.stop_i][0]
                    step = 2 if nxt - ss.cursor <= 12 else max(speed, 8)
                    ss.cursor = min(ss.cursor + step, nxt)
                    if ss.cursor >= nxt:
                        ss.stop_i += 1
                        ss.hold_until = now + HOLD
                elif done and now >= ss.hold_until:
                    ss.playing = False
                    st.rerun()
            else:
                if ss.cursor >= n_b - 1:
                    ss.playing = False
                    st.rerun()
                ss.cursor = min(ss.cursor + speed, n_b - 1)

    st.fragment(run_every=0.35 if ss.playing else None)(live)()

# -------------------------------------------------------------- strategies
with tab_strat:
    sm = d["strat"]
    if sm is None:
        st.info("Run Phase 4 to compare the repair strategies.")
    else:
        st.markdown(f"#### After the switch to {new}")
        a, b = st.columns(2, gap="large")
        col = {"Static": PENCIL, "Periodic": PENCIL, "Reweight": AMBER}
        f = go.Figure(go.Bar(
            x=sm["f1_after_drift"], y=sm["strategy"], orientation="h",
            marker=hatched([col.get(s, BLUE) for s in sm["strategy"]]),
            text=[f"{v:.2f}   {n} repairs" for v, n in zip(sm["f1_after_drift"], sm["adaptations"])],
            textposition="outside", cliponaxis=False))
        graph_paper(f, 380)
        f.update_layout(margin=dict(l=110, r=40, t=14, b=46))
        f.update_xaxes(range=[0, 1.18], title_text=f"F1 on {new}")
        f.update_yaxes(autorange="reversed", showgrid=False)
        a.plotly_chart(f, width="stretch", config=NOCHROME, theme=None)
        g = go.Figure(go.Scatter(
            x=sm["adapt_seconds_total"].clip(lower=0.1), y=sm["f1_after_drift"],
            mode="markers+text", text=sm["strategy"], textposition="top center",
            marker=dict(size=11, color=SHEET, line=dict(color=INK, width=1.6))))
        graph_paper(g, 380)
        g.update_xaxes(type="log", title_text="total time spent repairing (seconds, log scale)")
        g.update_yaxes(title_text=f"F1 on {new}")
        b.plotly_chart(g, width="stretch", config=NOCHROME, theme=None)
        show = sm.rename(columns={
            "strategy": "Strategy", "f1_home_stream": f"F1 {home}", "f1_after_drift": f"F1 {new}",
            "recall_after_drift": "Recall", "fpr_after_drift": "False-positive rate",
            "adaptations": "Repairs", "adaptations_before_drift": "Repairs before the change",
            "adapt_seconds_total": "Repair time (s)"})
        keep = [c for c in ["Strategy", f"F1 {home}", f"F1 {new}", "Recall",
                            "False-positive rate", "Repairs", "Repairs before the change",
                            "Repair time (s)"] if c in show]
        lab_table(show[keep].round(3))
        abl = (d["p4"] or {}).get("ttl_ablation")
        if abl:
            st.markdown(f"<p class='quiet'>Shortcut test. Without the TTL features the "
                        f"never-repaired model scores "
                        f"{abl.get(f'f1_without_ttl_{new}', float('nan')):.2f} on {new} and "
                        f"{abl.get(f'f1_without_ttl_{home}', float('nan')):.2f} on {home}. "
                        "TTL explains part of the collapse, not all of it.</p>",
                        unsafe_allow_html=True)

# --------------------------------------------------------------- federated
with tab_fed:
    fr = d["fed"]
    if fr is None:
        st.info("Run Phase 5 to see the federated results.")
    else:
        st.markdown("#### Can organisations train one detector without sharing traffic?")
        orgs = [c.replace("f1_", "") for c in fr if c.startswith("f1_") and c != "f1_mean"]
        f = go.Figure()
        for o, c, shp in zip(orgs, [BLUE, AMBER, RED], ["/", "\\", "x"]):
            f.add_trace(go.Bar(name=f"tested on {o}", x=fr["setting"], y=fr[f"f1_{o}"],
                               marker=hatched(c, shp)))
        graph_paper(f, 400)
        f.update_layout(barmode="group", showlegend=True, bargap=0.25,
                        legend=dict(orientation="h", y=1.1, x=0, bgcolor="rgba(0,0,0,0)"))
        f.update_yaxes(range=[0, 1.05], title_text="F1")
        f.update_xaxes(showgrid=False)
        st.plotly_chart(f, width="stretch", config=NOCHROME, theme=None)
        cen = fr.loc[fr["setting"] == "Centralised", "f1_mean"]
        fav = fr.loc[fr["setting"] == "FedAvg", "f1_mean"]
        if len(cen) and len(fav):
            st.markdown(f"<p class='quiet'>Sharing only model weights, federated averaging "
                        f"reaches {fav.iloc[0] / cen.iloc[0] * 100:.1f}% of the model trained on "
                        "pooled data. No flow leaves its organisation.</p>",
                        unsafe_allow_html=True)
        t = fr[["setting", "private", "f1_mean", "mia_auc_mean"] +
               [c for c in fr if c.startswith("epsilon_spent")]].rename(columns={
                   "setting": "Setting", "private": "Traffic stays private", "f1_mean": "Mean F1",
                   "mia_auc_mean": "Membership-attack AUC (0.5 = no leak)"})
        t.columns = [c.replace("epsilon_spent_", "ε spent, ") for c in t.columns]
        t["Traffic stays private"] = t["Traffic stays private"].map({True: "yes", False: "no"})
        lab_table(t.round(3))
