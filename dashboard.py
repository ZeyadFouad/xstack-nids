"""
X-STACK NIDS - live replay dashboard (Phase 6).

Replays the saved results of Phases 2-5 - nothing is retrained, so it starts instantly:
  Replay      a two-channel chart recorder: drift (channel 1) and F1 (channel 2) drawn
              batch by batch, with event marks, the SHAP "why", and an incident notebook
  Strategies  how each adaptation strategy did after the drift, and at what cost
  Federated   organisations learning together, privacy vs utility, the membership attack

Run (from ~/xstack-nids):
  pip install streamlit plotly
  streamlit run dashboard.py --theme.base light --theme.primaryColor "#23303A" \
      --theme.backgroundColor "#E6EBE9" --theme.secondaryBackgroundColor "#D9E0DD" \
      --theme.textColor "#23303A"
Then open http://localhost:8501   (add ?t=420 to the address to jump to batch 420)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

DATA = Path("data/processed")
DESK, SHEET = "#E6EBE9", "#F3F5F1"            # desk behind the paper, the chart paper itself
GRID, GRID_MINOR = "#C9D6CF", "#DFE7E2"       # printed millimetre grid, faint green-grey
INK, BLUE, RED, AMBER, PENCIL = "#23303A", "#1F5FAD", "#B8322A", "#B7800A", "#98A39F"
FONT = "Barlow Semi Condensed, Barlow, Arial Narrow, sans-serif"
ROLL = 10
NICE = {"label-free vote": "Traffic changed. 2 of 3 label-free detectors agree",
        "delayed labels (PH)": "Error rate rose on the labels that just arrived",
        "F1 guard": "F1 fell below 0.6 on labelled traffic"}

st.set_page_config(page_title="X-STACK NIDS", page_icon="〰", layout="wide")
_CSS = f"""
<link href="https://fonts.googleapis.com/css2?family=Barlow+Semi+Condensed:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  html, body, [class*="st-"], .stMarkdown, .stTabs, button, input, label, textarea {{
    font-family: {FONT} !important; }}
  .stMarkdown, .stMarkdown p, h1, h2, h3, h4, label {{ color: {INK}; }}
  [data-testid="stIconMaterial"], .material-symbols-rounded, .material-icons,
  span[translate="no"] {{ font-family: "Material Symbols Rounded" !important; }}
  header[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer {{
    display: none !important; }}
  .block-container {{ padding-top: 2rem; max-width: 1380px; }}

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

  .cap {{ font-size: .98rem; color: #4E5E5A; margin: .2rem 0 -.2rem 0; }}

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
    ss.setdefault("cursor", min(int(st.query_params.get("t", 0)), n_b - 1))
    ss.setdefault("playing", False)
    c1, c2, c3, c4 = st.columns([2.2, 2, 1, 1], vertical_alignment="bottom")
    default = strategies.index("Incremental") if "Incremental" in strategies else 0
    strat = c1.selectbox("Repair strategy", strategies, index=default)
    speed = c2.slider("Chart speed (batches per step)", 1, 25, 6)
    if c3.button("Pause" if ss.playing else "Play", width="stretch", type="primary"):
        ss.playing = not ss.playing
        if ss.playing and ss.cursor >= n_b - 1:
            ss.cursor = 0
        st.rerun()
    if c4.button("Rewind", width="stretch"):
        ss.cursor, ss.playing = 0, False
        st.rerun()
    if not ss.playing:
        ss.cursor = st.slider("Batch", 0, n_b - 1, ss.cursor, label_visibility="collapsed")

    cs = counts[counts["strategy"] == strat].sort_values("batch").reset_index(drop=True)
    static = counts[counts["strategy"] == "Static"].sort_values("batch").reset_index(drop=True)
    f1_s, f1_static = rolling_f1(cs), rolling_f1(static)
    lg = log[log["strategy"] == strat] if log is not None and len(log) else pd.DataFrame()
    alarms = lg[lg["event"] == "alarm"] if len(lg) else pd.DataFrame(columns=["batch"])
    adapts = lg[lg["event"] == "adapt"] if len(lg) else pd.DataFrame(columns=["batch"])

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
        x = np.arange(n_b)
        cut = x <= t
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07)
        # channel 1: drift
        fig.add_trace(go.Scatter(x=x[cut], y=shap_ratio[cut], mode="lines",
                                 line=dict(color=INK, width=1.4),
                                 hovertemplate="drift %{y:.1f}× alarm level<extra></extra>"),
                      row=1, col=1)
        fig.add_hline(y=1, line=dict(color=RED, width=1, dash="dot"), row=1, col=1)
        # channel 2: F1 (the never-repaired model in pencil, the chosen strategy in blue ink)
        fig.add_trace(go.Scatter(x=x[cut], y=f1_static[cut], mode="lines",
                                 line=dict(color=PENCIL, width=1.3, dash="dot"),
                                 hovertemplate="never repaired %{y:.2f}<extra></extra>"),
                      row=2, col=1)
        fig.add_trace(go.Scatter(x=x[cut], y=f1_s[cut], mode="lines",
                                 line=dict(color=BLUE, width=2.2),
                                 hovertemplate=f"{strat} %{{y:.2f}}<extra></extra>"),
                      row=2, col=1)
        # pen tips at the current batch
        if t > 0:
            fig.add_trace(go.Scatter(x=[t], y=[shap_ratio[t]], mode="markers", hoverinfo="skip",
                                     marker=dict(color=INK, size=7)), row=1, col=1)
            ok = np.where(~np.isnan(f1_s[:t + 1]))[0]
            if len(ok):
                fig.add_trace(go.Scatter(x=[ok[-1]], y=[f1_s[ok[-1]]], mode="markers",
                                         hoverinfo="skip", marker=dict(color=BLUE, size=8)),
                              row=2, col=1)
        # event pens: short ticks in the margin of each channel
        for b in alarms[alarms["batch"] <= t]["batch"]:
            fig.add_shape(type="line", x0=b, x1=b, y0=0.86, y1=1, xref="x", yref="y domain",
                          line=dict(color=RED, width=2.4))
        for b in adapts[adapts["batch"] <= t]["batch"]:
            fig.add_shape(type="line", x0=b, x1=b, y0=0, y1=0.14, xref="x2", yref="y2 domain",
                          line=dict(color=AMBER, width=2.4))
        if t >= boundary:  # the real change, drawn across both channels
            fig.add_shape(type="line", x0=boundary, x1=boundary, y0=0, y1=1, xref="x",
                          yref="paper", line=dict(color=INK, width=1.2, dash="dash"))
            fig.add_annotation(x=boundary, y=1.012, xref="x", yref="paper", yanchor="bottom",
                               xanchor="left", showarrow=False, text=f" {new} begins",
                               font=dict(size=13, color=INK))
        graph_paper(fig, 470)
        fig.update_layout(margin=dict(l=80, r=24, t=26, b=44))
        top = np.log10(max(shap_ratio.max(), 10)) + 0.25
        fig.update_yaxes(type="log", range=[-2, top], row=1, col=1,
                         tickvals=[0.01, 0.1, 1, 10, 100, 1000],
                         ticktext=["0.01", "0.1", "1", "10", "100", "1000"],
                         minor=dict(showgrid=False), title_text="ch 1  drift")
        fig.update_yaxes(range=[-0.03, 1.05], row=2, col=1, title_text="ch 2  F1",
                         dtick=0.25, minor=dict(dtick=0.05))
        fig.update_xaxes(range=[0, n_b - 1], dtick=50, minor=dict(dtick=10))
        fig.update_xaxes(title_text=f"batch  ({batch_size:,} flows each)", row=2, col=1)
        fig.add_annotation(x=n_b - 1, y=0, xref="x", yref="y", xanchor="right",
                           yanchor="bottom", showarrow=False, text="alarm level ",
                           font=dict(color=RED, size=12))
        return fig

    def live():
        t = ss.cursor
        st.markdown("<p class='cap'>Red pen: drift alarm. Amber pen: repair. Dotted pencil on "
                    "channel 2: the same model if it never repairs itself.</p>",
                    unsafe_allow_html=True)
        st.plotly_chart(recorder(t), width="stretch", config=NOCHROME)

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
                st.plotly_chart(h, width="stretch", config=NOCHROME)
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
        a.plotly_chart(f, width="stretch", config=NOCHROME)
        g = go.Figure(go.Scatter(
            x=sm["adapt_seconds_total"].clip(lower=0.1), y=sm["f1_after_drift"],
            mode="markers+text", text=sm["strategy"], textposition="top center",
            marker=dict(size=11, color=SHEET, line=dict(color=INK, width=1.6))))
        graph_paper(g, 380)
        g.update_xaxes(type="log", title_text="total time spent repairing (seconds, log scale)")
        g.update_yaxes(title_text=f"F1 on {new}")
        b.plotly_chart(g, width="stretch", config=NOCHROME)
        show = sm.rename(columns={
            "strategy": "Strategy", "f1_home_stream": f"F1 {home}", "f1_after_drift": f"F1 {new}",
            "recall_after_drift": "Recall", "fpr_after_drift": "False-positive rate",
            "adaptations": "Repairs", "adaptations_before_drift": "Repairs before the change",
            "adapt_seconds_total": "Repair time (s)"})
        keep = [c for c in ["Strategy", f"F1 {home}", f"F1 {new}", "Recall",
                            "False-positive rate", "Repairs", "Repairs before the change",
                            "Repair time (s)"] if c in show]
        st.dataframe(show[keep].round(3), hide_index=True, width="stretch")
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
        st.plotly_chart(f, width="stretch", config=NOCHROME)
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
        t = t.round(3).astype(object).where(t.notna(), "–")
        st.dataframe(t, hide_index=True, width="stretch")
