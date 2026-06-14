import streamlit as st
import pandas as pd
import json
import time
import os
import io
import plotly.express as px
import plotly.graph_objects as go
from fpdf import FPDF

import search_core
import scoring
import llm_features

# ─── Secure API Key ───
try:
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except (KeyError, FileNotFoundError):
    pass

st.set_page_config(
    page_title="NovaSearch AI · Talent Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── FAISS loader ───
DATA_DIR = os.path.join(
    os.path.dirname(__file__),
    "[PUB] India_runs_data_and_ai_challenge",
    "India_runs_data_and_ai_challenge",
)
EMBEDDINGS_PATH = os.path.join(DATA_DIR, "candidate_embeddings.npy")
CANDIDATES_PATH = os.path.join(DATA_DIR, "candidates_clean.parquet")

@st.cache_resource
def load_search_engine():
    if os.path.exists(EMBEDDINGS_PATH):
        return search_core.CandidateSearchIndex(CANDIDATES_PATH, EMBEDDINGS_PATH)
    return None

search_index = load_search_engine()

# ─── Session state defaults ───
_defaults = {
    "dark_mode": True,
    "compare_list": [],
    "show_compare": False,
    "results": [],
    "jd_text": "",
    "selected_candidate": None,
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────
#  DESIGN SYSTEM  —  Entire CSS in one block
# ─────────────────────────────────────────────
FONT_URL = "https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap"

DARK_VARS = """
    --bg-app: #0c0e1a;
    --bg-sidebar: #10132a;
    --bg-card: #161938;
    --bg-card-hover: #1c2048;
    --bg-surface: #1a1d3a;
    --bg-input: #12152e;
    --accent: #7c6aff;
    --accent-dim: rgba(124,106,255,.12);
    --accent-glow: rgba(124,106,255,.25);
    --text-0: #f0f0fa;
    --text-1: #b0b0d0;
    --text-2: #6a6a90;
    --green: #34d399;
    --green-dim: rgba(52,211,153,.12);
    --red: #f87171;
    --red-dim: rgba(248,113,113,.12);
    --amber: #fbbf24;
    --amber-dim: rgba(251,191,36,.12);
    --border: rgba(255,255,255,.06);
    --border-hover: rgba(124,106,255,.35);
    --shadow: 0 2px 20px rgba(0,0,0,.35);
"""

LIGHT_VARS = """
    --bg-app: #f4f5fa;
    --bg-sidebar: #ffffff;
    --bg-card: #ffffff;
    --bg-card-hover: #f0f1fa;
    --bg-surface: #f8f9fe;
    --bg-input: #f0f1f8;
    --accent: #6c5ce7;
    --accent-dim: rgba(108,92,231,.08);
    --accent-glow: rgba(108,92,231,.18);
    --text-0: #1a1a2e;
    --text-1: #4a4a6a;
    --text-2: #8888a8;
    --green: #16a34a;
    --green-dim: rgba(22,163,74,.08);
    --red: #dc2626;
    --red-dim: rgba(220,38,38,.08);
    --amber: #d97706;
    --amber-dim: rgba(217,119,6,.08);
    --border: rgba(0,0,0,.08);
    --border-hover: rgba(108,92,231,.30);
    --shadow: 0 2px 16px rgba(0,0,0,.06);
"""

CSS = f"""
<style>
@import url('{FONT_URL}');
:root {{ {DARK_VARS} }}

/* ── Reset ── */
html, body, [class*="css"] {{ font-family: 'Inter', -apple-system, sans-serif; }}
#MainMenu, footer {{ visibility: hidden; }}
.stDeployButton {{ display: none; }}

/* ── App bg ── */
.stApp {{ background: var(--bg-app); }}

/* ── Main column ── */
.block-container {{
    padding: 2.5rem 2.5rem 3rem;
    max-width: 1260px;
}}

/* ── Sidebar ── */
[data-testid="stSidebar"] {{
    background: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border);
}}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{
    color: var(--text-1);
    font-size: .92rem;
}}

/* ── Typography ── */
.nova-title {{
    font-size: 2.8rem;
    font-weight: 800;
    letter-spacing: -.02em;
    background: linear-gradient(135deg, var(--accent), #a78bfa, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    line-height: 1.15;
}}
.nova-sub {{
    font-size: 1.05rem;
    color: var(--text-2);
    margin: 4px 0 1.8rem;
    font-weight: 400;
}}

/* ── KPI strip ── */
.kpi-strip {{
    display: flex;
    gap: 12px;
    margin-bottom: 1.5rem;
    flex-wrap: wrap;
}}
.kpi-card {{
    flex: 1;
    min-width: 160px;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    transition: border-color .25s, box-shadow .25s;
}}
.kpi-card:hover {{
    border-color: var(--border-hover);
    box-shadow: 0 0 20px var(--accent-glow);
}}
.kpi-label {{
    font-size: .72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: .06em;
    color: var(--text-2);
    margin-bottom: 4px;
}}
.kpi-value {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.6rem;
    font-weight: 600;
    color: var(--text-0);
    line-height: 1.2;
}}
.kpi-value.accent {{ color: var(--accent); }}
.kpi-value.green  {{ color: var(--green); }}

/* ── Candidate card ── */
.c-card {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.3rem 1.6rem;
    margin-bottom: 14px;
    transition: border-color .25s, box-shadow .25s, transform .18s;
}}
.c-card:hover {{
    border-color: var(--border-hover);
    box-shadow: var(--shadow);
    transform: translateY(-1px);
}}
.c-header {{
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: .85rem;
}}
.c-avatar {{
    width: 48px; height: 48px;
    border-radius: 14px;
    background: linear-gradient(135deg, var(--accent), #a78bfa);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.15rem; font-weight: 700; color: #fff;
    flex-shrink: 0;
}}
.c-meta {{ flex: 1; }}
.c-name {{
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--text-0);
    display: flex; align-items: center; gap: 8px;
}}
.c-rank {{
    font-size: .7rem; font-weight: 700;
    color: var(--accent);
    background: var(--accent-dim);
    padding: 2px 10px;
    border-radius: 20px;
}}
.c-role {{
    font-size: .88rem;
    color: var(--text-1);
    margin-top: 2px;
}}
.c-score-box {{ text-align: right; }}
.c-score {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.2rem;
    font-weight: 700;
    line-height: 1;
}}
.c-score-label {{ font-size: .72rem; color: var(--text-2); }}

/* ── Score bar ── */
.score-bar-track {{
    height: 5px;
    background: var(--bg-surface);
    border-radius: 3px;
    overflow: hidden;
    margin: .7rem 0;
}}
.score-bar-fill {{
    height: 100%;
    border-radius: 3px;
    transition: width .6s ease;
}}

/* ── Skill badges ── */
.skills-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin: .7rem 0; }}
.skill {{
    font-size: .78rem; font-weight: 500;
    padding: 4px 12px; border-radius: 20px;
}}
.skill.hit  {{ background: var(--green-dim); color: var(--green); border: 1px solid rgba(52,211,153,.18); }}
.skill.miss {{ background: var(--red-dim);   color: var(--red);   border: 1px solid rgba(248,113,113,.18); }}

/* ── Narrative ── */
.narr {{
    background: var(--bg-surface);
    border-radius: 10px;
    padding: .85rem 1.1rem;
    font-size: .92rem;
    color: var(--text-1);
    line-height: 1.72;
    margin: .7rem 0;
}}
.narr-label {{
    display: block;
    font-size: .68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .08em;
    color: var(--accent);
    margin-bottom: 4px;
}}

/* ── Flag chips ── */
.flags {{ display: flex; gap: 8px; flex-wrap: wrap; }}
.flag {{
    font-size: .82rem;
    padding: 6px 14px;
    border-radius: 8px;
    flex: 1; min-width: 200px;
}}
.flag.warn {{ background: var(--red-dim); color: var(--red); border: 1px solid rgba(248,113,113,.12); }}
.flag.good {{ background: var(--green-dim); color: var(--green); border: 1px solid rgba(52,211,153,.12); }}

/* ── Hero empty state ── */
.hero {{
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    text-align: center;
    padding: 100px 20px 60px;
}}
.hero-icon {{
    font-size: 5rem;
    background: linear-gradient(135deg, var(--accent), #a78bfa, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 12px;
    animation: pulse-glow 3s ease-in-out infinite;
}}
@keyframes pulse-glow {{
    0%, 100% {{ opacity: .85; filter: brightness(1); }}
    50%      {{ opacity: 1;   filter: brightness(1.25); }}
}}
.hero h2 {{
    font-size: 2.4rem;
    font-weight: 700;
    color: var(--text-0);
    margin: 0 0 14px;
}}
.hero p {{
    font-size: 1.1rem;
    color: var(--text-1);
    max-width: 560px;
    line-height: 1.65;
}}
.hero .stats-row {{
    display: flex; gap: 40px; margin-top: 36px;
}}
.hero .stat-block {{
    text-align: center;
}}
.hero .stat-number {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: var(--accent);
}}
.hero .stat-label {{
    font-size: .78rem;
    color: var(--text-2);
    margin-top: 2px;
    text-transform: uppercase;
    letter-spacing: .06em;
}}

/* ── Compare panel ── */
.cmp-panel {{
    background: var(--bg-card);
    border: 1px solid var(--border-hover);
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
}}
.cmp-panel h3 {{ color: var(--text-0); margin-top: 0; }}
.cmp-dim {{
    display: flex; justify-content: space-between;
    padding: 6px 0; border-bottom: 1px solid var(--border);
    font-size: .92rem;
}}
.cmp-dim span {{ color: var(--text-1); }}
.cmp-dim .win {{ color: var(--green); font-weight: 600; }}

/* ── Timing strip ── */
.timing {{
    display: flex;
    gap: 1.2rem;
    flex-wrap: wrap;
    background: var(--accent-dim);
    border: 1px solid rgba(124,106,255,.18);
    border-radius: 10px;
    padding: 10px 18px;
    margin-bottom: 1.2rem;
    font-size: .85rem;
    color: var(--text-1);
    align-items: center;
}}
.timing b {{ color: var(--text-0); }}
.timing .total {{ margin-left: auto; }}
.timing .total b {{ color: var(--accent); }}

/* ── Sidebar section labels ── */
.sb-label {{
    font-size: .68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .1em;
    color: var(--text-2);
    margin: 1.6rem 0 .5rem;
}}
</style>
"""

def apply_theme():
    """Inject the correct CSS variables for light or dark mode."""
    if st.session_state.dark_mode:
        vars_block = DARK_VARS
    else:
        vars_block = LIGHT_VARS
    st.markdown(f"<style>:root {{ {vars_block} }}</style>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  INJECT CSS
# ─────────────────────────────────────────────
st.markdown(CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.session_state.dark_mode = st.toggle("🌙 Dark mode", value=st.session_state.dark_mode)
    apply_theme()

    st.markdown('<div class="sb-label">📋 Job description</div>', unsafe_allow_html=True)
    default_jd = (
        "We are looking for a Senior Backend Engineer with deep expertise in Python, "
        "FastAPI, and Postgres. You should have experience with Docker and AWS. "
        "5+ years of experience required."
    )
    jd_text = st.text_area("JD", value=default_jd, height=160, label_visibility="collapsed")
    st.session_state.jd_text = jd_text

    st.markdown('<div class="sb-label">⚙️ Algorithm tuning</div>', unsafe_allow_html=True)

    skill_weight = st.slider(
        "Skill match importance  ⓘ",
        0.0, 1.0, 0.6, 0.05,
        help="How heavily to weight semantic keyword matching.",
    )
    growth_weight = st.slider(
        "Upward career growth  ⓘ",
        0.0, 1.0, 0.3, 0.05,
        help="Weight for promotion velocity and title trajectory.",
    )
    activity_weight = st.slider(
        "Recent activity  ⓘ",
        0.0, 1.0, 0.2, 0.05,
        help="Weight for recently updated profiles.",
    )

    st.markdown("---")
    demo_mode = st.toggle("🚀 Offline demo mode", value=True)
    search_btn = st.button("Run AI Search", type="primary", use_container_width=True)


# ─────────────────────────────────────────────
#  COMPONENTS
# ─────────────────────────────────────────────

def score_color(s):
    if s >= 80: return "var(--green)"
    if s >= 60: return "var(--amber)"
    return "var(--red)"


def render_kpis(candidates, times):
    total = times["vector"] + times["ai"]
    avg = sum(c["score"] for c in candidates) / max(len(candidates), 1)
    st.markdown(f"""
    <div class="kpi-strip">
        <div class="kpi-card">
            <div class="kpi-label">Candidates screened</div>
            <div class="kpi-value">100,000</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Top matches</div>
            <div class="kpi-value accent">{len(candidates)}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Avg. match score</div>
            <div class="kpi-value green">{avg:.0f}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Total latency</div>
            <div class="kpi-value">{total:.2f}s</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_timing_strip(times):
    total = times["vector"] + times["ai"]
    st.markdown(f"""
    <div class="timing">
        <span>✨ <b>100,000</b> candidates screened</span>
        <span>⚡ Vector: <b>{times['vector']:.2f}s</b></span>
        <span>🧠 AI re-rank: <b>{times['ai']:.2f}s</b></span>
        <span class="total">Total: <b>{total:.2f}s</b></span>
    </div>
    """, unsafe_allow_html=True)


def render_scatter(candidates):
    df_p = pd.DataFrame([{
        "Name": c["name"],
        "Skill Match": c["radar"]["skill"],
        "Career Growth": c["radar"]["growth"],
        "Score": c["score"],
        "Exp": 8 + c.get("years_exp", 5) * 2.5,
    } for c in candidates])

    fig = px.scatter(
        df_p, x="Skill Match", y="Career Growth",
        hover_name="Name", hover_data={"Score": True, "Exp": False},
        size="Exp", color_discrete_sequence=["#7c6aff"],
        labels={"Skill Match": "Skill match →", "Career Growth": "↑ Career growth"},
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[35, 105], gridcolor="rgba(255,255,255,.04)", linecolor="rgba(255,255,255,.15)",
                   title_font=dict(color="#9898b8", size=12), tickfont=dict(color="#9898b8", size=11)),
        yaxis=dict(range=[35, 105], gridcolor="rgba(255,255,255,.04)", linecolor="rgba(255,255,255,.15)",
                   title_font=dict(color="#9898b8", size=12), tickfont=dict(color="#9898b8", size=11)),
        margin=dict(l=50, r=30, t=30, b=50), height=340,
    )
    fig.add_annotation(x=88, y=48, text="Skilled, plateaued", showarrow=False, font=dict(color="#f87171", size=11), opacity=.6)
    fig.add_annotation(x=88, y=96, text="★ Hire now", showarrow=False, font=dict(color="#34d399", size=11), opacity=.6)
    fig.add_annotation(x=48, y=96, text="Hidden gem", showarrow=False, font=dict(color="#fbbf24", size=11), opacity=.6)

    st.markdown("#### 🗺️ Talent Pool Map")
    st.plotly_chart(fig, use_container_width=True, key="scatter_main")
    st.caption("Dot size = years of experience · Hover for details")


def render_radar(radar_data, key_suffix=""):
    cats = ["Skill", "Experience", "Growth", "Culture fit", "Availability"]
    vals = list(radar_data.values())
    cats_c = cats + [cats[0]]
    vals_c = vals + [vals[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=vals_c, theta=cats_c, fill="toself",
        fillcolor="rgba(124,106,255,.15)",
        line=dict(color="#7c6aff", width=2),
        hoverinfo="text",
        text=[f"{c}: {v}" for c, v in zip(cats, vals)] + [""],
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=False, range=[0, 100]),
            angularaxis=dict(
                tickfont=dict(color="#9898b8", size=10),
                gridcolor="rgba(255,255,255,.04)",
                linecolor="rgba(255,255,255,.06)",
            ),
        ),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=40, t=25, b=25), height=220,
    )
    st.plotly_chart(fig, use_container_width=True, key=f"radar_{key_suffix}")


def render_card(c, rank):
    """Render a single candidate card with all sub-features."""
    # Compare checkbox — use on_change callback to avoid widget state conflicts
    cmp_key = f"cmp_{rank}"
    def _on_compare_change():
        if st.session_state[cmp_key]:
            if c["name"] not in st.session_state.compare_list:
                st.session_state.compare_list.append(c["name"])
        else:
            if c["name"] in st.session_state.compare_list:
                st.session_state.compare_list.remove(c["name"])

    st.checkbox(
        "⚖️ Compare",
        key=cmp_key,
        value=c["name"] in st.session_state.compare_list,
        on_change=_on_compare_change,
    )

    # Skill badges
    skills_html = ""
    for s in c["skills_matched"]:
        skills_html += f'<span class="skill hit">✓ {s}</span>'
    for s in c["skills_missing"]:
        skills_html += f'<span class="skill miss">✗ {s}</span>'

    sc = c["score"]
    sc_col = score_color(sc)

    st.markdown(f"""
    <div class="c-card">
        <div class="c-header">
            <div class="c-avatar">{c['name'][0]}</div>
            <div class="c-meta">
                <div class="c-name"><span class="c-rank">#{rank}</span> {c['name']}</div>
                <div class="c-role">{c['title']}</div>
            </div>
            <div class="c-score-box">
                <div class="c-score" style="color:{sc_col}">{sc}</div>
                <div class="c-score-label">/ 100</div>
            </div>
        </div>
        <div class="score-bar-track">
            <div class="score-bar-fill" style="width:{sc}%; background:linear-gradient(90deg,{sc_col}88,{sc_col});"></div>
        </div>
        <div class="skills-row">{skills_html}</div>
        <div class="narr"><span class="narr-label">AI Analysis</span>{c['narrative']}</div>
        <div class="flags">
            <div class="flag warn">⚑ {c['caution']}</div>
            <div class="flag good">⬆ {c['standout']}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Radar + Interview Prep side by side
    col_l, col_r = st.columns([1, 1])
    with col_l:
        render_radar(c["radar"], key_suffix=str(rank))
    with col_r:
        with st.expander("💡 Interview Prep"):
            qs = c.get("interview_questions", [])
            if qs:
                for i, q in enumerate(qs, 1):
                    st.markdown(f"**Q{i}.** {q}")
            else:
                st.caption("Click 'Run AI Search' with demo mode off to generate targeted questions.")

    # Ask AI chat
    chat_key = f"chat_{rank}"
    if chat_key not in st.session_state:
        st.session_state[chat_key] = []
    with st.expander(f"💬 Ask AI about {c['name'].split()[0]}"):
        for msg in st.session_state[chat_key]:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
        if prompt := st.chat_input(
            f"E.g. Does {c['name'].split()[0]} know microservices?",
            key=f"input_{rank}",
        ):
            st.session_state[chat_key].append({"role": "user", "content": prompt})
            st.rerun()


def render_compare_panel(candidates):
    """Side-by-side comparison of two selected candidates."""
    names = st.session_state.compare_list
    a = next(c for c in candidates if c["name"] == names[0])
    b = next(c for c in candidates if c["name"] == names[1])
    dims = ["Skill", "Experience", "Growth", "Culture fit", "Availability"]
    a_vals = list(a["radar"].values())
    b_vals = list(b["radar"].values())

    st.markdown('<div class="cmp-panel">', unsafe_allow_html=True)
    st.markdown(f"### ⚖️ {a['name']}  vs  {b['name']}")

    col_a, col_b = st.columns(2)
    with col_a:
        render_radar(a["radar"], key_suffix="cmp_a")
        st.markdown(f"**Score: {a['score']}** / 100")
    with col_b:
        render_radar(b["radar"], key_suffix="cmp_b")
        st.markdown(f"**Score: {b['score']}** / 100")

    # Dimension comparison
    rows = ""
    for dim, av, bv in zip(dims, a_vals, b_vals):
        a_cls = ' class="win"' if av > bv else ""
        b_cls = ' class="win"' if bv > av else ""
        rows += f'<div class="cmp-dim"><span>{dim}</span><span{a_cls}>{av}</span><span{b_cls}>{bv}</span></div>'
    st.markdown(rows, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if st.button("✕ Close comparison"):
        st.session_state.show_compare = False
        st.rerun()


def generate_pdf(candidates, jd_text):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(124, 106, 255)
    pdf.cell(0, 10, "NovaSearch AI", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(100, 100, 130)
    pdf.cell(0, 6, "Candidate Discovery Report", ln=True)
    pdf.ln(4)
    pdf.set_draw_color(124, 106, 255)
    pdf.set_line_width(0.5)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(8)
    for i, c in enumerate(candidates[:10], 1):
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(30, 30, 50)
        name = c["name"].encode("ascii", "replace").decode()
        pdf.cell(0, 8, f"#{i}  {name}  --  Score: {c['score']}/100", ln=True)
        pdf.set_font("Helvetica", "I", 10)
        pdf.set_text_color(100, 100, 130)
        title = c["title"].encode("ascii", "ignore").decode()
        pdf.cell(0, 6, title, ln=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(50, 50, 70)
        narr = c["narrative"].encode("ascii", "ignore").decode()
        pdf.multi_cell(0, 6, narr)
        pdf.ln(5)
    return bytes(pdf.output())


def get_demo_data():
    return [
        {
            "name": "Sarah Jenkins", "title": "Senior Backend Engineer · Stripe", "score": 94, "years_exp": 6,
            "skills_matched": ["Python", "FastAPI", "Postgres", "Docker", "AWS"], "skills_missing": ["Kubernetes"],
            "narrative": "Sarah perfectly aligns with this role. She has 6 years of backend experience primarily using Python and Postgres, and recently led a major migration to AWS using Docker containers. Her progression from IC to tech lead in 2 years demonstrates exceptional growth velocity.",
            "caution": "No Kubernetes experience — may need ramp-up time for container orchestration.",
            "standout": "Promoted to Lead Engineer after just 2 years. Open-source contributor.",
            "radar": {"skill": 94, "experience": 88, "growth": 91, "culture": 76, "availability": 80},
            "interview_questions": [
                "Walk me through how you'd optimize a slow Postgres query on a 50M-row table with multiple JOINs.",
                "Design a microservices architecture for a real-time payment processing system.",
                "Describe your approach to containerizing a monolith — what breaks first?",
            ],
        },
        {
            "name": "David Chen", "title": "Backend Developer · Shopify", "score": 82, "years_exp": 5,
            "skills_matched": ["Python", "Postgres", "Docker"], "skills_missing": ["FastAPI", "AWS"],
            "narrative": "David is a strong Python developer with solid database skills. However, he lacks direct experience with FastAPI and cloud deployment on AWS, which are key requirements for this role.",
            "caution": "Missing explicit AWS and FastAPI experience; would require ramp-up time.",
            "standout": "Highly active contributor; immediately available. Strong open-source portfolio.",
            "radar": {"skill": 85, "experience": 70, "growth": 65, "culture": 80, "availability": 95},
            "interview_questions": [
                "Since you haven't used AWS directly, how would you approach learning our cloud stack?",
                "Compare Flask, Django REST, and FastAPI — when would you choose each?",
                "Describe a time you had to debug a production database issue under pressure.",
            ],
        },
        {
            "name": "Priya Sharma", "title": "Software Engineer III · Google", "score": 78, "years_exp": 4,
            "skills_matched": ["Python", "Docker", "AWS"], "skills_missing": ["FastAPI", "Postgres"],
            "narrative": "Priya brings strong cloud-native experience from Google with extensive AWS and Docker usage. Her gap is on the database side — she has primarily used BigQuery and Spanner rather than Postgres.",
            "caution": "No Postgres experience; primarily used proprietary Google databases.",
            "standout": "Built a production ML pipeline serving 1M+ daily requests.",
            "radar": {"skill": 78, "experience": 65, "growth": 88, "culture": 72, "availability": 70},
            "interview_questions": [
                "How does Postgres differ from BigQuery for OLTP workloads?",
                "Design a data migration strategy from Spanner to Postgres.",
                "Walk me through building a CI/CD pipeline for a Python microservice.",
            ],
        },
    ]


# ─────────────────────────────────────────────
#  MAIN APP
# ─────────────────────────────────────────────

# Title
st.markdown('<h1 class="nova-title">NovaSearch AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="nova-sub">Enterprise Talent Intelligence Platform</p>', unsafe_allow_html=True)

# ── Search execution ──
if search_btn:
    t0 = time.time()
    if demo_mode:
        with st.spinner("Analyzing talent pool…"):
            time.sleep(1.0)
        candidates = get_demo_data()
        t_vector, t_ai = 0.48, 0.72
    else:
        if search_index is None:
            st.error("Embeddings are still generating. Please use **Offline Demo Mode** for now.")
            st.stop()
        try:
            with st.spinner("Extracting JD & running vector search…"):
                jd_reqs = search_core.extract_jd_requirements(st.session_state.jd_text)
                top_50 = search_index.semantic_search(st.session_state.jd_text, top_k=50)
                df_50 = pd.DataFrame(top_50)
            t_vector = time.time() - t0
            t1 = time.time()
            with st.spinner("Applying dynamic scoring & LLM re-ranking…"):
                w = {"semantic": skill_weight, "career": growth_weight, "activity": activity_weight}
                df_scored = scoring.apply_multi_signal_scoring(df_50, jd_reqs, weights=w)
                df_top = df_scored.sort_values("composite_score", ascending=False).head(25)
                evals = llm_features.evaluate_and_rerank(df_top, st.session_state.jd_text)
            candidates = []
            for ev in evals:
                try:
                    row = df_top[df_top["candidate_id"] == ev["candidate_id"]].iloc[0]
                except IndexError:
                    continue
                skills_str = str(row["skills"]).lower()
                matched = [s for s in jd_reqs.get("required_skills", []) if s.lower() in skills_str]
                missed  = [s for s in jd_reqs.get("required_skills", []) if s.lower() not in skills_str]
                candidates.append({
                    "name": row["name"], "title": row["current_title"],
                    "score": int(row["composite_score"]), "years_exp": row["experience_years"],
                    "skills_matched": matched, "skills_missing": missed,
                    "narrative": ev["match_narrative"],
                    "caution": ev["red_flag"], "standout": ev["green_flag"],
                    "radar": {
                        "skill": int(row["semantic_score"] * 100),
                        "experience": min(100, int(row["experience_years"] * 10)),
                        "growth": int(row["trajectory_score"] * 100),
                        "culture": 80,
                        "availability": int(row["activity_score"] * 100),
                    },
                    "interview_questions": [],
                    "rank": 0, # Will be set below
                })
            candidates.sort(key=lambda x: x["score"], reverse=True)
            for i, c in enumerate(candidates, 1):
                c["rank"] = i
            t_ai = time.time() - t1
        except Exception as e:
            if "429" in str(e) or "quota" in str(e).lower():
                st.warning("⏳ **Gemini API rate limit reached.** The free tier allows ~15 requests/minute. Please wait 30-60 seconds and try again, or switch to **Offline Demo Mode**.")
            else:
                st.error(f"Search failed: {e}")
            st.stop()

    st.session_state.results = candidates
    st.session_state.search_time = {"vector": t_vector, "ai": t_ai}
    st.session_state.compare_list = []
    st.session_state.show_compare = False

# ── Results view ──
if st.session_state.results:
    candidates = st.session_state.results
    times = st.session_state.get("search_time", {"vector": 0.48, "ai": 0.72})

    # KPI cards
    render_kpis(candidates, times)

    # Timing strip
    render_timing_strip(times)

    # Actions row
    col_pdf, col_spacer = st.columns([1, 4])
    with col_pdf:
        pdf_bytes = generate_pdf(candidates, st.session_state.jd_text)
        st.download_button("📄 Export PDF", pdf_bytes, "novasearch_report.pdf", "application/pdf")

    # Scatter plot
    render_scatter(candidates)

    st.markdown("---")

    # Compare bar
    if len(st.session_state.compare_list) == 2:
        c1, c2 = st.columns([3, 1])
        with c1:
            st.info(f"Comparing: **{st.session_state.compare_list[0]}** vs **{st.session_state.compare_list[1]}**")
        with c2:
            if st.button("⚖️ Compare now", type="primary"):
                st.session_state.show_compare = True
                st.rerun()

    if st.session_state.show_compare:
        render_compare_panel(candidates)
        st.markdown("---")

    # Candidate cards
    for i, c in enumerate(candidates, 1):
        render_card(c, i)

else:
    # ── Empty state hero ──
    st.markdown("""
    <div style="display:flex; flex-direction:column; align-items:center; justify-content:center;
                min-height: 65vh; text-align:center; padding: 0 20px;">
        <div style="font-size:5rem; background:linear-gradient(135deg,#7c6aff,#a78bfa,#c084fc);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                    margin-bottom:12px; animation:pulse-glow 3s ease-in-out infinite;">✦</div>
        <h2 style="color:var(--text-0); font-size:2.4rem; font-weight:700; margin:0 0 14px;">
            Awaiting Intelligence
        </h2>
        <p style="color:var(--text-1); font-size:1.1rem; max-width:560px; line-height:1.65; margin:0 0 36px;">
            Paste your <b>Job Description</b> in the sidebar, tune the algorithm weights,
            and click <b>Run AI Search</b> to instantly rank 100,000 candidates.
        </p>
        <div style="display:flex; gap:50px; margin-top:0;">
            <div style="text-align:center;">
                <div style="font-family:'JetBrains Mono',monospace; font-size:2rem; font-weight:700; color:#7c6aff;">100k</div>
                <div style="font-size:.78rem; color:var(--text-2); margin-top:2px; text-transform:uppercase; letter-spacing:.06em;">Profiles indexed</div>
            </div>
            <div style="text-align:center;">
                <div style="font-family:'JetBrains Mono',monospace; font-size:2rem; font-weight:700; color:#7c6aff;">384-D</div>
                <div style="font-size:.78rem; color:var(--text-2); margin-top:2px; text-transform:uppercase; letter-spacing:.06em;">Vector space</div>
            </div>
            <div style="text-align:center;">
                <div style="font-family:'JetBrains Mono',monospace; font-size:2rem; font-weight:700; color:#7c6aff;">&lt;2s</div>
                <div style="font-size:.78rem; color:var(--text-2); margin-top:2px; text-transform:uppercase; letter-spacing:.06em;">End-to-end</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
