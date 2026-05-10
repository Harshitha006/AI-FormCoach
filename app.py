"""
Module 5 — Dashboard (Streamlit)
----------------------------------
A clean analytics dashboard for reviewing workout history,
fatigue trends, form scores, and corrective drill recommendations.

Run:
    streamlit run app.py

Pages:
  1. Live session     — embedded OpenCV feed + live metrics
  2. Session history  — table of recent sessions + per-session detail
  3. Form analysis    — form score trend, top mistakes per exercise
  4. Fatigue trends   — fatigue state across reps, signal charts
  5. Drills           — recommended corrective drills from mistake memory

Requires:
    pip install streamlit plotly pandas
    (plus all previous module requirements)
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from pathlib import Path

from database import WorkoutDB
from coach    import Coach, CORRECTIVE_DRILLS
from rep_counter import EXERCISE_CONFIG


# ─── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Fitness Trainer",
    page_icon="🏋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Styling ──────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Dark sidebar */
section[data-testid="stSidebar"] {
    background: #0f0f0f;
    border-right: 1px solid #1f1f1f;
}
section[data-testid="stSidebar"] * { color: #c8c8c8 !important; }
section[data-testid="stSidebar"] .stRadio label { font-size: 0.9rem; }

/* Metric cards */
div[data-testid="metric-container"] {
    background: #111;
    border: 1px solid #1e1e1e;
    border-radius: 10px;
    padding: 16px 20px;
}
div[data-testid="metric-container"] label { color: #666 !important; font-size: 0.75rem !important; letter-spacing: 0.08em; text-transform: uppercase; }
div[data-testid="metric-container"] div[data-testid="stMetricValue"] { color: #f0f0f0 !important; font-family: 'DM Mono', monospace; font-size: 1.8rem !important; }

/* State badges */
.badge-fresh     { background:#0d2e1a; color:#4ade80; border:1px solid #166534; padding:3px 10px; border-radius:99px; font-size:0.75rem; font-family:'DM Mono',monospace; }
.badge-fatiguing { background:#1a1a00; color:#facc15; border:1px solid #713f12; padding:3px 10px; border-radius:99px; font-size:0.75rem; font-family:'DM Mono',monospace; }
.badge-unsafe    { background:#2a0a0a; color:#f87171; border:1px solid #7f1d1d; padding:3px 10px; border-radius:99px; font-size:0.75rem; font-family:'DM Mono',monospace; }

/* Drill card */
.drill-card {
    background: #111;
    border: 1px solid #1e1e1e;
    border-left: 3px solid #f59e0b;
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 12px;
}
.drill-card h4 { margin:0 0 4px; color:#f59e0b; font-size:0.95rem; }
.drill-card p  { margin:0; color:#888; font-size:0.85rem; }

/* Section headers */
.section-label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #444;
    margin-bottom: 8px;
    font-family: 'DM Mono', monospace;
}

/* Mistake row */
.mistake-row {
    display:flex; align-items:center; gap:12px;
    padding: 10px 14px;
    background:#111; border:1px solid #1a1a1a; border-radius:8px;
    margin-bottom:8px;
}
.mistake-bar-wrap { flex:1; background:#1a1a1a; border-radius:4px; height:6px; }
.mistake-bar { height:6px; border-radius:4px; background:#ef4444; }
.mistake-pct { font-family:'DM Mono',monospace; font-size:0.78rem; color:#666; min-width:40px; text-align:right; }
.mistake-label { font-size:0.82rem; color:#aaa; }
</style>
""", unsafe_allow_html=True)


# ─── DB connection (cached) ────────────────────────────────────────────────────

@st.cache_resource
def get_db():
    return WorkoutDB()

db = get_db()


# ─── Sidebar nav ──────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 🏋 AI Trainer")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["Overview", "Session Detail", "Form Analysis", "Fatigue Trends", "Drills"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("<p style='font-size:0.72rem;color:#333;'>data/workout_history.db</p>",
                unsafe_allow_html=True)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def fmt_date(ts):
    if not ts:
        return "—"
    return datetime.fromtimestamp(ts).strftime("%d %b %Y  %H:%M")

def fmt_duration(start, end):
    if not start or not end:
        return "—"
    secs = int(end - start)
    return f"{secs // 60}m {secs % 60}s"

def state_badge(state):
    cls = {"fresh":"badge-fresh","fatiguing":"badge-fatiguing","unsafe":"badge-unsafe"}.get(state, "badge-fresh")
    return f'<span class="{cls}">{state}</span>'

PLOTLY_THEME = dict(
    plot_bgcolor="#0a0a0a",
    paper_bgcolor="#0a0a0a",
    font_color="#888",
    font_family="DM Mono",
    xaxis=dict(gridcolor="#1a1a1a", linecolor="#222"),
    yaxis=dict(gridcolor="#1a1a1a", linecolor="#222"),
)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Overview
# ══════════════════════════════════════════════════════════════════════════════

if page == "Overview":
    st.markdown("## Overview")

    sessions = db.recent_sessions(limit=20)

    if not sessions:
        st.info("No sessions recorded yet. Run `demo_module4.py` to record your first workout.")
        st.stop()

    # ── Top metrics ──
    total_sessions = len(sessions)
    total_reps     = sum(s["total_reps"] or 0 for s in sessions)
    total_sets     = sum(s["total_sets"] or 0 for s in sessions)
    avg_form       = sum(s["avg_form_score"] or 0 for s in sessions) / max(total_sessions, 1)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sessions",  total_sessions)
    c2.metric("Total reps", total_reps)
    c3.metric("Total sets", total_sets)
    c4.metric("Avg form score", f"{round(avg_form * 100, 1)}%")

    st.markdown("---")

    # ── Form score over sessions ──
    st.markdown('<p class="section-label">Form score trend</p>', unsafe_allow_html=True)
    df_sess = pd.DataFrame(sessions)
    df_sess["date"]       = df_sess["started_at"].apply(fmt_date)
    df_sess["form_score"] = (df_sess["avg_form_score"].fillna(0) * 100).round(1)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_sess["date"], y=df_sess["form_score"],
        mode="lines+markers",
        line=dict(color="#4ade80", width=2),
        marker=dict(size=6, color="#4ade80"),
        fill="tozeroy", fillcolor="rgba(74,222,128,0.06)",
    ))
    fig.update_layout(
        **PLOTLY_THEME,
        height=220,
        margin=dict(l=0, r=0, t=12, b=0),
        yaxis_title="Form %",
        xaxis_title="",
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Sessions table ──
    st.markdown('<p class="section-label">Recent sessions</p>', unsafe_allow_html=True)
    rows = []
    for s in sessions:
        import json
        exs = json.loads(s["exercises"] or "[]")
        rows.append({
            "Date":       fmt_date(s["started_at"]),
            "Duration":   fmt_duration(s["started_at"], s["ended_at"]),
            "Exercises":  ", ".join(exs) if exs else "—",
            "Sets":       s["total_sets"] or 0,
            "Reps":       s["total_reps"] or 0,
            "Form score": f"{round((s['avg_form_score'] or 0)*100,1)}%",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Session Detail
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Session Detail":
    st.markdown("## Session detail")

    sessions = db.recent_sessions(limit=30)
    if not sessions:
        st.info("No sessions yet.")
        st.stop()

    options = {fmt_date(s["started_at"]): s["id"] for s in sessions}
    chosen_label = st.selectbox("Select session", list(options.keys()))
    session_id   = options[chosen_label]

    sets = db.session_sets(session_id)
    if not sets:
        st.warning("No sets recorded for this session.")
        st.stop()

    # Per-set summary
    st.markdown('<p class="section-label">Sets</p>', unsafe_allow_html=True)
    set_rows = []
    for s in sets:
        set_rows.append({
            "Set":          s["set_number"],
            "Exercise":     s["exercise"].replace("_", " ").title(),
            "Reps":         f"{s['reps_completed']}/{s['reps_target']}",
            "Form score":   f"{round((s['form_score'] or 0)*100,1)}%",
            "Avg rep time": f"{round(s['avg_duration'] or 0,1)}s",
            "Avg ROM":      f"{round(s['avg_rom'] or 0,1)}°",
            "Fatigue":      s["fatigue_state"] or "fresh",
        })
    df_sets = pd.DataFrame(set_rows)
    st.dataframe(df_sets, use_container_width=True, hide_index=True)

    # Fatigue across reps
    fat_hist = db.fatigue_history(session_id)
    if fat_hist:
        st.markdown("---")
        st.markdown('<p class="section-label">Fatigue signals across reps</p>',
                    unsafe_allow_html=True)

        df_fat = pd.DataFrame(fat_hist)
        df_fat["rep_label"] = df_fat.apply(
            lambda r: f"S{r['set_number']} R{r['rep_number']}", axis=1
        )
        df_fat["speed_drop_pct"]    = (df_fat["speed_drop"].fillna(0) * 100).round(1)
        df_fat["rom_drop_pct"]      = (df_fat["rom_drop"].fillna(0) * 100).round(1)
        df_fat["stability_ratio"]   = df_fat["stability_ratio"].fillna(1.0).round(2)

        color_map = {"fresh":"#4ade80","fatiguing":"#facc15","unsafe":"#f87171"}
        df_fat["color"] = df_fat["state"].map(color_map).fillna("#4ade80")

        col1, col2 = st.columns(2)

        with col1:
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(
                x=df_fat["rep_label"],
                y=df_fat["speed_drop_pct"],
                marker_color=df_fat["color"],
                name="Speed drop %",
            ))
            fig2.update_layout(**PLOTLY_THEME, height=220,
                               margin=dict(l=0,r=0,t=20,b=0),
                               title=dict(text="Rep speed drop %", font_color="#555", font_size=12),
                               showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

        with col2:
            fig3 = go.Figure()
            fig3.add_trace(go.Bar(
                x=df_fat["rep_label"],
                y=df_fat["rom_drop_pct"],
                marker_color=df_fat["color"],
                name="ROM drop %",
            ))
            fig3.update_layout(**PLOTLY_THEME, height=220,
                               margin=dict(l=0,r=0,t=20,b=0),
                               title=dict(text="Range of motion drop %", font_color="#555", font_size=12),
                               showlegend=False)
            st.plotly_chart(fig3, use_container_width=True)

    # Form errors this session
    form_errs = db.form_error_summary(session_id)
    if form_errs:
        st.markdown("---")
        st.markdown('<p class="section-label">Form errors this session</p>',
                    unsafe_allow_html=True)
        df_form = pd.DataFrame(form_errs)
        df_form["exercise"] = df_form["exercise"].str.replace("_", " ").str.title()
        st.dataframe(df_form[["exercise","rule_id","severity","count"]],
                     use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Form Analysis
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Form Analysis":
    st.markdown("## Form analysis")

    exercises = list(EXERCISE_CONFIG.keys())
    selected  = st.selectbox("Exercise", [e.replace("_", " ").title() for e in exercises])
    exercise  = selected.lower().replace(" ", "_")

    trend = db.form_score_trend(exercise, limit=30)
    if not trend:
        st.info(f"No history for {selected} yet.")
        st.stop()

    df_trend = pd.DataFrame(trend)
    df_trend["form_pct"]   = (df_trend["form_score"].fillna(1.0) * 100).round(1)
    df_trend["date_label"] = df_trend["started_at"].apply(
        lambda x: datetime.fromtimestamp(x).strftime("%d %b") if x else "—"
    )
    df_trend["idx"] = range(len(df_trend))

    # Form score line
    st.markdown('<p class="section-label">Form score over sets</p>', unsafe_allow_html=True)

    color_seq = df_trend["fatigue_state"].map(
        {"fresh":"#4ade80","fatiguing":"#facc15","unsafe":"#f87171"}
    ).fillna("#4ade80")

    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(
        x=df_trend["idx"], y=df_trend["form_pct"],
        mode="lines", line=dict(color="#333", width=1.5),
        showlegend=False,
    ))
    fig4.add_trace(go.Scatter(
        x=df_trend["idx"], y=df_trend["form_pct"],
        mode="markers",
        marker=dict(color=color_seq, size=8, line=dict(color="#111", width=1.5)),
        text=df_trend["date_label"],
        hovertemplate="%{text}<br>Form: %{y:.1f}%<extra></extra>",
        showlegend=False,
    ))
    fig4.add_hrect(y0=80, y1=100, fillcolor="rgba(74,222,128,0.04)",
                   line_width=0, annotation_text="target zone",
                   annotation_position="top right",
                   annotation_font_color="#333")
    fig4.update_layout(
        **PLOTLY_THEME, height=260,
        margin=dict(l=0,r=0,t=12,b=0),
        yaxis=dict(range=[0, 105], title="Form %", gridcolor="#1a1a1a"),
        xaxis=dict(title="Set #", gridcolor="#1a1a1a"),
    )
    st.plotly_chart(fig4, use_container_width=True)

    # Mistake memory for this exercise
    st.markdown("---")
    st.markdown('<p class="section-label">Recurring mistakes</p>', unsafe_allow_html=True)

    mistakes = db.load_mistake_memory()
    ex_mistakes = [m for m in mistakes if m["exercise"] == exercise and m["count"] > 0]
    ex_mistakes.sort(key=lambda x: x["rate_pct"], reverse=True)

    if not ex_mistakes:
        st.success("No recurring mistakes logged yet.")
    else:
        for m in ex_mistakes:
            rate = min(m["rate_pct"], 100)
            flag = " 🔁" if m["recurring"] else ""
            st.markdown(f"""
            <div class="mistake-row">
              <div style="flex:0 0 160px;font-size:0.78rem;color:#555;font-family:'DM Mono',monospace">
                {m['rule_id'].replace('_',' ')}
              </div>
              <div style="flex:1">
                <div class="mistake-label">{m['message']}{flag}</div>
                <div class="mistake-bar-wrap" style="margin-top:4px">
                  <div class="mistake-bar" style="width:{rate}%"></div>
                </div>
              </div>
              <div class="mistake-pct">{rate:.0f}%</div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Fatigue Trends
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Fatigue Trends":
    st.markdown("## Fatigue trends")

    sessions = db.recent_sessions(limit=20)
    if not sessions:
        st.info("No sessions yet.")
        st.stop()

    options = {fmt_date(s["started_at"]): s["id"] for s in sessions}
    chosen  = st.selectbox("Session", list(options.keys()))
    sid     = options[chosen]

    fat = db.fatigue_history(sid)
    if not fat:
        st.warning("No fatigue data for this session.")
        st.stop()

    df = pd.DataFrame(fat)
    df["label"]          = df.apply(lambda r: f"S{r['set_number']}R{r['rep_number']}", axis=1)
    df["speed_pct"]      = (df["speed_drop"].fillna(0) * 100).round(1)
    df["rom_pct"]        = (df["rom_drop"].fillna(0) * 100).round(1)
    df["stability"]      = df["stability_ratio"].fillna(1.0).round(2)

    color_map = {"fresh":"#4ade80","fatiguing":"#facc15","unsafe":"#f87171"}
    df["color"] = df["state"].map(color_map).fillna("#4ade80")

    # State distribution donut
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown('<p class="section-label">State distribution</p>', unsafe_allow_html=True)
        state_counts = df["state"].value_counts()
        fig_pie = go.Figure(go.Pie(
            labels=state_counts.index,
            values=state_counts.values,
            hole=0.6,
            marker_colors=[color_map.get(s, "#4ade80") for s in state_counts.index],
        ))
        fig_pie.update_layout(
            **PLOTLY_THEME, height=220,
            margin=dict(l=0,r=0,t=0,b=0),
            showlegend=True,
            legend=dict(font_color="#666", font_size=11),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        st.markdown('<p class="section-label">Three fatigue signals per rep</p>',
                    unsafe_allow_html=True)
        fig_signals = go.Figure()
        fig_signals.add_trace(go.Scatter(
            x=df["label"], y=df["speed_pct"],
            mode="lines+markers", name="Speed drop %",
            line=dict(color="#60a5fa", width=1.5),
            marker=dict(size=5),
        ))
        fig_signals.add_trace(go.Scatter(
            x=df["label"], y=df["rom_pct"],
            mode="lines+markers", name="ROM drop %",
            line=dict(color="#f472b6", width=1.5),
            marker=dict(size=5),
        ))
        fig_signals.add_trace(go.Scatter(
            x=df["label"], y=df["stability"],
            mode="lines+markers", name="Stability ratio",
            line=dict(color="#fb923c", width=1.5),
            marker=dict(size=5),
        ))
        fig_signals.update_layout(
            **PLOTLY_THEME, height=220,
            margin=dict(l=0,r=0,t=8,b=0),
            legend=dict(font_size=11, font_color="#555"),
        )
        st.plotly_chart(fig_signals, use_container_width=True)

    # Heatmap — fatigue state per rep per set
    st.markdown("---")
    st.markdown('<p class="section-label">Fatigue heatmap</p>', unsafe_allow_html=True)

    state_num = {"fresh": 0, "fatiguing": 1, "unsafe": 2}
    df["state_num"] = df["state"].map(state_num).fillna(0)

    pivot = df.pivot_table(
        index="set_number", columns="rep_number",
        values="state_num", aggfunc="first"
    ).fillna(0)

    fig_heat = go.Figure(go.Heatmap(
        z=pivot.values,
        x=[f"Rep {c}" for c in pivot.columns],
        y=[f"Set {r}" for r in pivot.index],
        colorscale=[[0, "#0d2e1a"], [0.5, "#713f12"], [1, "#7f1d1d"]],
        showscale=False,
        hovertemplate="Set %{y}<br>%{x}<br>State: %{z}<extra></extra>",
    ))
    fig_heat.update_layout(
        **PLOTLY_THEME, height=180,
        margin=dict(l=0,r=0,t=8,b=0),
    )
    st.plotly_chart(fig_heat, use_container_width=True)
    st.caption("0 = fresh · 1 = fatiguing · 2 = unsafe")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Drills
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Drills":
    st.markdown("## Corrective drills")
    st.markdown("Drills are recommended based on mistakes that appear in 40%+ of your reps.")

    mistakes = db.load_mistake_memory()
    recurring = [m for m in mistakes if m["recurring"]]

    if not recurring:
        st.success("No recurring mistakes yet — keep training to build your profile.")
        st.stop()

    for m in sorted(recurring, key=lambda x: x["rate_pct"], reverse=True):
        drill = CORRECTIVE_DRILLS.get(m["rule_id"])
        if not drill:
            continue

        ex_label    = m["exercise"].replace("_", " ").title()
        error_label = m["message"]
        rate        = m["rate_pct"]

        with st.expander(f"**{drill['name']}** — {ex_label}  ·  {rate:.0f}% error rate",
                         expanded=True):
            c1, c2 = st.columns([3, 1])
            with c1:
                st.markdown(f"**Error:** {error_label}")
                st.markdown(f"**Drill:** {drill['desc']}")
            with c2:
                st.metric("Reps with error", f"{m['count']}/{m['total_reps']}")

    st.markdown("---")
    st.markdown('<p class="section-label">All mistake memory</p>', unsafe_allow_html=True)

    all_rows = []
    for m in mistakes:
        all_rows.append({
            "Exercise":    m["exercise"].replace("_", " ").title(),
            "Error":       m["message"][:55],
            "Count":       m["count"],
            "Total reps":  m["total_reps"],
            "Rate %":      m["rate_pct"],
            "Recurring":   "yes" if m["recurring"] else "—",
        })
    if all_rows:
        st.dataframe(pd.DataFrame(all_rows), use_container_width=True, hide_index=True)
