from __future__ import annotations

from datetime import datetime, date, timedelta
from functools import lru_cache
from html import escape
from pathlib import Path
import sys
import base64
import re

import streamlit as st

# -------------------------------------------------------------------
# BaitCheck AI — Streamlit UI
# -------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="BaitCheck AI · SMS Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Model loading
MODEL_CANDIDATES = [
    ROOT / "models" / "pipeline.joblib",
    ROOT / "pipeline.joblib",
]

MODEL_PATH = next(
    (p for p in MODEL_CANDIDATES if p.exists()),
    None
)

if MODEL_PATH is None:
    if (ROOT / "models").exists():
        MODEL_PATH = next(
            iter(sorted((ROOT / "models").glob("pipeline*.joblib"))),
            None
        )

    if MODEL_PATH is None:
        MODEL_PATH = next(
            iter(sorted(ROOT.glob("pipeline*.joblib"))),
            None
        )

BACKEND_MODEL_NAME = "Unavailable"

try:
    from prediction import predict
    import prediction as prediction_module

    if MODEL_PATH is None:
        raise FileNotFoundError(
            "Trained model not found. Place pipeline.joblib inside the models/ folder."
        )

    if MODEL_PATH != ROOT / "models" / "pipeline.joblib":
        import joblib

        @lru_cache(maxsize=1)
        def _load_fallback_model():
            return joblib.load(MODEL_PATH)

        prediction_module.model = _load_fallback_model

    # Validate the actual model artifact during startup, not just its filename.
    loaded_model = prediction_module.model()
    if not hasattr(loaded_model, "predict_proba"):
        raise TypeError("Loaded model does not provide predict_proba().")

    final_step = list(loaded_model.named_steps.values())[-1]
    BACKEND_MODEL_NAME = final_step.__class__.__name__
    BACKEND_READY = True
    BACKEND_ERROR = None

except Exception as exc:
    predict = None
    BACKEND_READY = False
    BACKEND_ERROR = f"{type(exc).__name__}: {exc}"


# -------------------------------------------------------------------
# THEME
# -------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
      --fg-bg: #101a21;
      --fg-sidebar: #17232b;
      --fg-card: #1f313a;
      --fg-panel: #19272f;
      --fg-line: #2a3b45;
      --fg-accent: #65b3a1;
      --fg-secondary: #93a4ae;
      --fg-copy: #eef3f5;
      --fg-muted: #93a4ae;
      --fg-danger: #e47f7f;
      --fg-success: #76c79e;
    }

    html, body, [class*="css"] {
      font-family: 'Inter', sans-serif;
    }

    .stApp {
      background: var(--fg-bg);
      color: var(--fg-copy);
    }

    [data-testid="stHeader"] {
      background: var(--fg-bg);
    }

    [data-testid="stToolbar"] {
      right: 1rem;
    }

    [data-testid="stSidebar"] {
      background: var(--fg-sidebar);
      border-right: 1px solid var(--fg-line);
    }

    [data-testid="stSidebar"] > div:first-child {
      padding-top: 1.7rem;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
      color: var(--fg-muted);
    }

    [data-testid="stSidebar"] .stRadio label {
      padding: .8rem .9rem;
      font-size: 1rem;
      border-radius: 9px;
      font-weight: 600;
    }

    [data-testid="stSidebar"] .stRadio label:hover {
      background: var(--fg-card);
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
      font-family: 'Manrope', sans-serif;
    }

    h1, h2, h3, h4 {
      font-family: 'Manrope', sans-serif !important;
      color: var(--fg-copy) !important;
      letter-spacing: -.035em;
    }

    p, li, label, span {
      color: inherit;
    }

    .block-container {
      max-width: 1720px;
      padding: 1.65rem 2.35rem 3rem;
    }

    [data-testid="stMetric"] {
      background: var(--fg-panel);
      border: 1px solid var(--fg-line);
      border-radius: 13px;
      padding: 1rem 1.1rem;
    }

    [data-testid="stMetricLabel"] p {
      color: var(--fg-muted) !important;
      font-size: .95rem;
      font-weight: 600;
    }

    [data-testid="stMetricValue"] {
      color: var(--fg-copy) !important;
      font-family: 'Manrope', sans-serif;
      font-size: 2.15rem;
      font-weight: 800;
    }

    [data-testid="stMetricDelta"] {
      font-size: .78rem;
    }

    .stButton > button,
    .stDownloadButton > button {
      border-radius: 9px;
      min-height: 3.05rem;
      font-size: 1rem;
      font-weight: 650;
      border: 1px solid var(--fg-line);
      transition: all .18s ease;
    }

    .stButton > button[kind="primary"] {
      background: var(--fg-accent);
      color: #0d1f1c;
      border-color: var(--fg-accent);
    }

    .stButton > button[kind="primary"]:hover {
      background: #7cc7b5;
      border-color: #7cc7b5;
      color: #0d1f1c;
      transform: translateY(-1px);
    }

    .stButton > button[kind="secondary"] {
      background: var(--fg-sidebar);
      color: var(--fg-copy);
    }

    .stButton > button[kind="secondary"]:hover {
      border-color: var(--fg-accent);
      color: var(--fg-accent);
    }

    .stTextArea textarea,
    .stTextInput input,
    .stSelectbox div[data-baseweb="select"] > div {
      background: #101a21 !important;
      color: var(--fg-copy) !important;
      border-color: var(--fg-line) !important;
      border-radius: 9px !important;
    }

    .stTextArea textarea:focus,
    .stTextInput input:focus {
      border-color: var(--fg-accent) !important;
      box-shadow: 0 0 0 1px var(--fg-accent) !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
      background: var(--fg-panel);
      border-color: var(--fg-line) !important;
      border-radius: 13px;
    }

    [data-testid="stDataFrame"] {
      border: 1px solid var(--fg-line);
      border-radius: 10px;
    }

    hr {
      border-color: var(--fg-line) !important;
    }

    .fg-brand {
      display:flex;
      align-items:center;
      gap:13px;
      padding: 0 .45rem 1.1rem;
    }

    .fg-brand-mark {
      width:45px;
      height:45px;
      border-radius:11px;
      display:grid;
      place-items:center;
      background:var(--fg-accent);
      color:#0d1f1c;
      font-size:22px;
      font-weight:800;
    }

    .fg-brand-name {
      font:800 20px 'Manrope',sans-serif;
      letter-spacing:-.7px;
      color:var(--fg-copy);
    }

    .fg-brand-sub {
      font-size:12px;
      color:var(--fg-muted);
      margin-top:3px;
    }

    .fg-workspace {
      color:var(--fg-muted);
      font-size:11px;
      font-weight:800;
      letter-spacing:1.5px;
      padding:.6rem .7rem .35rem;
    }

    .fg-topbar {
      display:flex;
      justify-content:space-between;
      align-items:center;
      gap:12px;
      border-bottom:1px solid var(--fg-line);
      padding:0 0 17px;
      margin-bottom:30px;
      color:var(--fg-muted);
      font-size:14px;
    }

    .fg-topbar strong {
      color:var(--fg-copy);
      font-weight:650;
    }

    .fg-env {
      border:1px solid var(--fg-line);
      background:var(--fg-sidebar);
      padding:7px 13px;
      border-radius:30px;
      font-size:12px;
      color:var(--fg-muted);
    }

    .fg-heading-kicker {
      color:var(--fg-accent);
      font-size:12px;
      font-weight:800;
      letter-spacing:1.7px;
      text-transform:uppercase;
      margin-bottom:5px;
    }

    .fg-heading-title {
      font:800 42px 'Manrope',sans-serif;
      letter-spacing:-1.1px;
      color:var(--fg-copy);
      margin:0 0 5px;
    }

    .fg-heading-desc {
      color:var(--fg-muted);
      font-size:16px;
      margin:0 0 23px;
    }

    .fg-panel {
      background:var(--fg-panel);
      border:1px solid var(--fg-line);
      border-radius:13px;
      padding:23px 25px;
      margin-bottom:19px;
    }

    .fg-panel-title {
      font:800 19px 'Manrope',sans-serif;
      color:var(--fg-copy);
      margin:0 0 5px;
    }

    .fg-muted {
      color:var(--fg-muted);
      font-size:14px;
    }

    .fg-stat-label {
      color:var(--fg-muted);
      font-size:14px;
      font-weight:600;
    }

    .fg-stat-value {
      color:var(--fg-copy);
      font:800 36px 'Manrope',sans-serif;
      margin:9px 0 4px;
    }

    .fg-stat-icon {
      width:39px;
      height:39px;
      border-radius:9px;
      display:grid;
      place-items:center;
      background:var(--fg-card);
      color:var(--fg-accent);
      font-size:20px;
      margin-bottom:15px;
    }

    .fg-pill {
      display:inline-flex;
      align-items:center;
      gap:6px;
      border-radius:30px;
      padding:5px 11px;
      font-size:13px;
      font-weight:700;
      border:1px solid var(--fg-line);
    }

    .fg-pill.safe {
      color:#76c79e;
      background:#223b36;
      border-color:#34574d;
    }

    .fg-pill.fraud {
      color:#f18c8c;
      background:#3b2d35;
      border-color:#69454c;
    }

    .fg-pill.medium {
      color:#e3be83;
      background:#3b352b;
      border-color:#66553b;
    }

    .fg-dot {
      width:7px;
      height:7px;
      border-radius:50%;
      display:inline-block;
      background:currentColor;
    }

    .fg-scan-row {
      display:grid;
      grid-template-columns:minmax(0,1fr) 120px 110px 100px;
      gap:12px;
      align-items:center;
      padding:15px 0;
      border-top:1px solid var(--fg-line);
      font-size:14px;
    }

    .fg-scan-text {
      overflow:hidden;
      text-overflow:ellipsis;
      white-space:nowrap;
      color:var(--fg-copy);
    }

    .fg-risk-high {
      color:var(--fg-danger);
    }

    .fg-risk-medium {
      color:#e3be83;
    }

    .fg-risk-low {
      color:var(--fg-success);
    }

    .fg-callout {
      border:1px solid var(--fg-line);
      background:#101a21;
      border-radius:10px;
      padding:13px 14px;
      margin:10px 0;
    }

    .fg-meter {
      height:8px;
      background:var(--fg-card);
      border-radius:20px;
      overflow:hidden;
      margin:9px 0 5px;
    }

    .fg-meter > span {
      display:block;
      height:100%;
      border-radius:20px;
      background:var(--fg-accent);
    }

    .fg-warning {
      background:#332b27;
      border:1px solid #66513a;
      color:#e9c38e;
      border-radius:9px;
      padding:11px 13px;
      font-size:14px;
      line-height:1.65;
      margin:10px 0;
    }

    .fg-success {
      background:#223b36;
      border:1px solid #34574d;
      color:#a4d8bb;
      border-radius:9px;
      padding:11px 13px;
      font-size:12px;
      line-height:1.55;
      margin:10px 0;
    }

    .fg-empty {
      text-align:center;
      color:var(--fg-muted);
      padding:28px 10px;
      border-top:1px solid var(--fg-line);
      font-size:13px;
    }

    @media(max-width:760px) {
      .fg-scan-row {
        grid-template-columns:minmax(0,1fr) 100px;
        gap:7px;
      }

      .fg-scan-row .fg-date,
      .fg-scan-row .fg-risk {
        display:none;
      }

      .fg-heading-title {
        font-size:25px;
      }
    }
    /* ---- design layer ---- */
    html, body, .stApp, .stApp p, .stApp button, .stApp input, .stApp textarea { font-family:'Manrope',sans-serif; }
    .block-container { padding:.7rem 1.6rem 2rem; max-width:1280px; }
    [data-testid="stHeader"] { background:transparent; height:0; min-height:0; }
    [data-testid="stAppDeployButton"], [data-testid="stMainMenu"] { display:none; }
    [data-testid="stSidebar"] { min-width:230px; max-width:230px; }
    .fg-brand { display:flex; gap:10px; align-items:center; padding:0 .2rem 1.1rem; }
    .fg-brand-mark { width:34px; height:34px; border-radius:9px; font-size:17px; }
    .fg-brand-name { font-size:16px; }
    .fg-brand-sub { font-size:11px; margin-top:1px; }
    .fg-workspace { font-size:10px; }
    [data-testid="stSidebar"] [data-testid="stRadio"], [data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]), [data-testid="stSidebar"] [role="radiogroup"] > div { width:100% !important; }
    [data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid="stMarkdownContainer"]) { display:none; }
    [data-testid="stSidebar"] [role="radiogroup"] { gap:4px; }
    [data-testid="stSidebar"] [role="radiogroup"] label { width:100%; padding:.5rem .7rem; margin:0; border-radius:8px; }
    [data-testid="stSidebar"] [role="radiogroup"] label p { color:#93a4ae; font-size:13px; font-weight:600; }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:#223c3b; box-shadow:inset 3px 0 #65b3a1; }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color:#eef3f5; }
    .fg-demo { border:1px solid #2a3b45; border-radius:10px; padding:10px 14px; margin-top:34vh; }
    .fg-demo b { display:block; font-size:13px; color:#eef3f5; }
    .fg-demo span { font-size:11px; color:#93a4ae; }
    .fg-topbar { font-size:12px; padding-bottom:10px; margin-bottom:8px; }
    .fg-env { font-size:11px; padding:4px 11px; }
    .fg-heading-kicker { font-size:10px; letter-spacing:1.6px; }
    .fg-heading-title { font-size:28px; line-height:1.25; margin:0; }
    .fg-heading-desc { font-size:13px; margin-bottom:4px; }
    [class*="st-key-card_"] { background:#19272f; border:1px solid #2a3b45 !important; border-radius:12px !important; padding:16px 18px !important; }
    .fg-panel-title { font-size:15px; letter-spacing:-.2px; margin:0; }
    .fg-muted { font-size:12px; }
    .stButton > button, .stButton > button[kind="primary"] { min-height:2.35rem; border-radius:8px; font-size:13px; }
    .stButton > button p { font-size:13px; }
    .stButton > button[kind="primary"] p { color:#0d1f1c; font-weight:800; }
    .fg-stat { background:#19272f; border:1px solid #2a3b45; border-radius:12px; padding:14px 16px; margin-bottom:4px; }
    .fg-stat-top { display:flex; justify-content:space-between; align-items:center; }
    .fg-stat-label { font-size:12px; }
    .fg-stat .fg-stat-value { font-size:26px; line-height:1.3; margin:2px 0 4px; }
    .fg-stat .fg-stat-icon { width:28px; height:28px; font-size:14px; margin:0; }
    .fg-trend { display:inline-block; background:#223c3b; color:#76c79e; border-radius:5px; padding:1px 6px; margin-right:6px; font-weight:700; }
    .fg-legend { display:flex; gap:16px; font-size:12px; margin:2px 0 6px; }
    .fg-plot { display:flex; gap:10px; }
    .fg-yaxis { display:flex; flex-direction:column; justify-content:space-between; height:150px; color:#93a4ae; font-size:10px; text-align:right; min-width:24px; }
    .fg-chart { flex:1; }
    .fg-chart img { width:100%; height:150px; display:block; }
    .fg-days { display:flex; justify-content:space-between; color:#93a4ae; font-size:10px; padding:8px 0 0 34px; }
    .fg-shield { width:74px; height:74px; border-radius:50%; background:#223c3b; border:1px solid #35574f; display:grid; place-items:center; margin:12px auto 10px; }
    .fg-info { border-top:1px solid #2a3b45; padding-top:8px; margin-top:8px; display:flex; justify-content:space-between; font-size:12px; }
    .fg-thead { display:grid; grid-template-columns:5fr 1.4fr 1.4fr 1fr .3fr; gap:1rem; color:#93a4ae; font-size:11px; border-top:1px solid #2a3b45; padding-top:9px; }
    [class*="st-key-row_"] { border-top:1px solid #2a3b45; padding:3px 0; }
    [class*="st-key-row_"] button { justify-content:flex-start; color:#eef3f5; padding:0; min-height:2rem; }
    [class*="st-key-row_"] button > div { justify-content:flex-start; min-width:0; }
    [class*="st-key-row_"] button p { font-size:12.5px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    [class*="st-key-row_"] button:hover p { color:#65b3a1; }
    [class*="st-key-row_"] [data-testid="stMarkdownContainer"] { margin-bottom:0; }
    .st-key-view_all button { border:0 !important; background:transparent !important; color:#65b3a1 !important; justify-content:flex-end; }
    .stSelectbox div[data-baseweb="select"] > div, [data-testid="stSelectbox"] [role="group"] { background:#19272f !important; font-size:12px; }
    .stSelectbox input { font-size:12px; }
    .fg-cell { font-size:12px; color:#93a4ae; }
    .fg-cell .fg-pill { font-size:11px; padding:2px 9px; }
    .fg-label-safe { color:#76c79e; }
    .fg-label-fraud { color:#e47f7f; }
    .fg-cell.fg-risk-high { color:#e47f7f; }
    .fg-cell.fg-risk-medium { color:#e3be83; }
    .fg-cell.fg-risk-low { color:#76c79e; }
    @media(max-width:760px) { .block-container { padding:2.8rem .8rem; } .fg-demo { margin-top:24px; } .fg-thead { display:none; } }
    </style>
    """,
    unsafe_allow_html=True,
)
# -------------------------------------------------------------------
# STATE
# -------------------------------------------------------------------

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "scans" not in st.session_state:
    st.session_state.scans = []

if "selected_scan_id" not in st.session_state:
    st.session_state.selected_scan_id = None

if "message_to_scan" not in st.session_state:
    st.session_state.message_to_scan = ""


def go(page: str) -> None:
    st.session_state.page = page

    st.session_state.nav_sync = page

    st.rerun()


def risk_class(risk: str) -> str:
    return {
        "High": "high",
        "Medium": "medium",
        "Low": "low"
    }.get(risk, "low")


def classification_class(label: str) -> str:
    return "fraud" if label == "Fraudulent" else "safe"


def current_scan():
    scan_id = st.session_state.selected_scan_id

    return next(
        (
            s for s in st.session_state.scans
            if s["id"] == scan_id
        ),
        None
    )


def render_heading(
    kicker: str,
    title: str,
    description: str
) -> None:

    st.markdown(
        f'<div class="fg-heading-kicker">{escape(kicker)}</div>'
        f'<div class="fg-heading-title">{escape(title)}</div>'
        f'<div class="fg-heading-desc">{escape(description)}</div>',
        unsafe_allow_html=True,
    )


def md_safe(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]<>()#+\-.!|~$:])", r"\\\1", text)


def render_scan_rows(
    scans,
    key_prefix: str,
    limit: int | None = None,
) -> None:

    visible = scans[:limit] if limit else scans

    if not visible:
        st.markdown(
            '<div class="fg-empty">No scans yet. Analyze an SMS to see it here.</div>',
            unsafe_allow_html=True
        )
        return

    widths = [5, 1.4, 1.4, 1, .3]

    st.markdown(
        '<div class="fg-thead"><div>Message preview</div><div>Classification</div>'
        '<div>Date &amp; time</div><div>Risk level</div><div></div></div>',
        unsafe_allow_html=True,
    )

    for scan in visible:

        label = scan["label"]
        risk = scan["risk"]
        stamp = scan["created_at"].strftime("%b %d, %I:%M %p").replace(" 0", " ")
        text = " ".join(scan["text"].split())
        preview = text if len(text) <= 48 else text[:48].rstrip() + "…"

        with st.container(key=f"row_{key_prefix}_{scan['id']}"):

            cols = st.columns(widths, vertical_alignment="center")

            if cols[0].button(
                md_safe(preview),
                key=f"{key_prefix}_{scan['id']}",
                type="tertiary",
                icon=":material/chat_bubble:",
                width="stretch",
                help="View analysis",
            ):
                st.session_state.selected_scan_id = scan["id"]
                go("Analysis Results")

            cells = [
                f'<div class="fg-cell"><span class="fg-pill {classification_class(label)}">'
                f'<span class="fg-dot"></span>{escape(label)}</span></div>',
                f'<div class="fg-cell">{escape(stamp)}</div>',
                f'<div class="fg-cell fg-risk-{risk_class(risk)}">{escape(risk)} risk</div>',
                '<div class="fg-cell">›</div>',
            ]

            for column, cell in zip(cols[1:], cells):
                column.markdown(cell, unsafe_allow_html=True)


def activity_chart(legit: list[int], fraud: list[int]) -> str:
    """Smooth area chart, returned as an inline SVG image."""
    width, height = 1200, 150
    base = height - 4
    peak = max(1, -(-max(max(legit), max(fraud)) // 4)) * 4
    step = width / (len(legit) - 1)

    parts = [
        f'<line x1="0" x2="{width}" y1="{y}" y2="{y}" stroke="#333" vector-effect="non-scaling-stroke"/>'
        for y in (6, 41, 76, 111, base)
    ]

    for values, colour in ((legit, "#76c79e"), (fraud, "#e47f7f")):
        pts = [(i * step, base - v / peak * (base - 6)) for i, v in enumerate(values)]
        line = f"M{pts[0][0]},{pts[0][1]:.1f}"
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            mid = (x0 + x1) / 2
            line += f" C{mid},{y0:.1f} {mid},{y1:.1f} {x1},{y1:.1f}"
        if colour == "#76c79e":
            parts.append(f'<path d="{line} L{width},{base} L0,{base} Z" fill="{colour}" opacity=".14"/>')
        parts.append(f'<path d="{line}" fill="none" stroke="{colour}" stroke-width="3" vector-effect="non-scaling-stroke"/>')

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'preserveAspectRatio="none">{"".join(parts)}</svg>'
    )
    data = base64.b64encode(svg.encode()).decode()
    return f'<img alt="Detection activity" src="data:image/svg+xml;base64,{data}">'


# -------------------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------------------

with st.sidebar:

    st.markdown(
        '<div class="fg-brand">'
        '<div class="fg-brand-mark">⛨</div><div>'
        '<div class="fg-brand-name">BaitCheck <span style="color:#65b3a1">AI</span></div>'
        '<div class="fg-brand-sub">SMS Security Platform</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="fg-workspace">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    nav_items = [
        "Dashboard",
        "SMS Scanner",
        "Scan History"
    ]

    if "sidebar_navigation" not in st.session_state:
        st.session_state.sidebar_navigation = "Dashboard"

    if "nav_sync" in st.session_state:
        target = st.session_state.pop("nav_sync")
        st.session_state.sidebar_navigation = target if target in nav_items else None

    st.radio(
        "Workspace navigation",
        nav_items,
        label_visibility="collapsed",
        format_func=lambda x: {
            "Dashboard": ":material/dashboard:  Dashboard",
            "SMS Scanner": ":material/document_scanner:  SMS Scanner",
            "Scan History": ":material/history:  Scan History",
        }[x],
        key="sidebar_navigation",
        on_change=lambda: st.session_state.update(page=st.session_state.sidebar_navigation),
    )

    st.markdown(
        '<div class="fg-demo"><b>Demo workspace</b><span>Local prototype</span></div>',
        unsafe_allow_html=True,
    )


# -------------------------------------------------------------------
# HEADER
# -------------------------------------------------------------------

page = st.session_state.page


if not BACKEND_READY:

    st.warning(
        "The interface loaded, but the ML model is not ready. "
        + (
            BACKEND_ERROR
            or "Check the model file location."
        )
    )


# -------------------------------------------------------------------
# DASHBOARD
# -------------------------------------------------------------------

if page == "Dashboard":

    col_head, col_action = st.columns([5, 1], vertical_alignment="center")

    with col_head:
        render_heading(
            "Security overview",
            "Dashboard",
            "Monitor SMS activity and review potential fraud.",
        )

    with col_action:
        if st.button("Scan SMS", icon=":material/document_scanner:", type="primary", width="stretch"):
            go("SMS Scanner")

    scans = st.session_state.scans
    today = date.today()
    last_days = [today - timedelta(days=i) for i in range(6, -1, -1)]
    previous_days = {d - timedelta(days=7) for d in last_days}

    def trend(label: str | None) -> str:
        matching = [s for s in scans if label is None or s["label"] == label]
        now = sum(s["created_at"].date() in last_days for s in matching)
        before = sum(s["created_at"].date() in previous_days for s in matching)
        if not before:
            return '<span class="fg-trend">New</span>vs. previous 7 days'
        return f'<span class="fg-trend">{(now - before) / before * 100:+.1f}%</span>vs. previous 7 days'

    stats = [
        ("Total SMS analyzed", None, "#eef3f5"),
        ("Legitimate messages", "Legitimate", "#76c79e"),
        ("Fraudulent messages", "Fraudulent", "#e47f7f"),
    ]

    icons = ["💬", "✓", "⚠"]

    for column, (title, label, colour), icon in zip(st.columns(3, gap="small"), stats, icons):
        count = sum(label is None or s["label"] == label for s in scans)
        column.markdown(
            f'<div class="fg-stat"><div class="fg-stat-top"><div class="fg-stat-label">{title}</div>'
            f'<div class="fg-stat-icon" style="color:{colour}">{icon}</div></div>'
            f'<div class="fg-stat-value">{count:,}</div>'
            f'<div class="fg-muted">{trend(label)}</div></div>',
            unsafe_allow_html=True,
        )

    chart_col, status_col = st.columns([2.3, 1], gap="small")

    with chart_col:
        with st.container(border=True, key="card_chart", height=350):
            title_col, range_col = st.columns([3, 1])
            title_col.markdown(
                '<div class="fg-panel-title">Detection activity</div>'
                '<div class="fg-muted">Message volume by classification over time.</div>',
                unsafe_allow_html=True,
            )
            span = range_col.selectbox(
                "Time range",
                [7, 14, 30],
                format_func=lambda n: f"Last {n} days",
                label_visibility="collapsed",
            )
            days = [today - timedelta(days=i) for i in range(span - 1, -1, -1)]
            counts = {
                label: [
                    sum(s["label"] == label and s["created_at"].date() == d for s in scans)
                    for d in days
                ]
                for label in ("Legitimate", "Fraudulent")
            }
            top = max(1, -(-max(map(max, counts.values())) // 4)) * 4
            ticks = "".join(f"<span>{top * k // 4}</span>" for k in range(4, -1, -1))
            shown = [days[round(k * (span - 1) / 6)] for k in range(7)]
            st.markdown(
                '<div class="fg-legend"><span class="fg-label-safe">● Legitimate</span>'
                '<span class="fg-label-fraud">● Fraudulent</span></div>'
                f'<div class="fg-plot"><div class="fg-yaxis">{ticks}</div>'
                f'<div class="fg-chart">{activity_chart(counts["Legitimate"], counts["Fraudulent"])}</div></div>'
                '<div class="fg-days">'
                + "".join(f"<span>{d.strftime('%b %d')}</span>" for d in shown)
                + "</div>",
                unsafe_allow_html=True,
            )

    with status_col:
        with st.container(border=True, key="card_status", height=350):
            shield = base64.b64encode(
                b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#65b3a1" '
                b'stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round">'
                b'<path d="M12 2.5 20 5.5V12c0 5-3.5 8-8 9.5C7.500 20 4 17 4 12V5.500Z"/>'
                b'<path d="m8.500 11.800 2.500 2.500 4.500-4.800"/></svg>'
            ).decode()
            pill = "safe" if BACKEND_READY else "fraud"
            state = "Ready" if BACKEND_READY else "Offline"
            st.markdown(
                '<div style="display:flex;justify-content:space-between;align-items:center">'
                '<div class="fg-panel-title">Protection status</div>'
                f'<span class="fg-pill {pill}" style="font-size:11px;padding:2px 9px">'
                f'<span class="fg-dot"></span>{state}</span></div>'
                f'<div class="fg-shield"><img width="32" alt="" src="data:image/svg+xml;base64,{shield}"></div>'
                '<div style="text-align:center">'
                f'<div style="font-weight:800;font-size:13px">SMS detection is {state.lower()}</div>'
                '<div class="fg-muted" style="margin:4px 0 10px">Scan a message to check for fraud signals.</div></div>'
                '<div class="fg-info"><span class="fg-muted">Detection engine</span><b>ML pipeline</b></div>'
                '<div class="fg-info"><span class="fg-muted">Data handling</span><b>Session only</b></div>',
                unsafe_allow_html=True,
            )

    with st.container(border=True, key="card_recent"):
        title_col, link_col = st.columns([5, 1])
        title_col.markdown(
            '<div class="fg-panel-title">Recent scans</div>'
            '<div class="fg-muted">Latest messages analyzed in this workspace.</div>',
            unsafe_allow_html=True,
        )
        if link_col.button("View all scans →", type="tertiary", key="view_all"):
            go("Scan History")
        render_scan_rows(scans, "recent", limit=4)


# -------------------------------------------------------------------
# SMS SCANNER
# -------------------------------------------------------------------

elif page == "SMS Scanner":

    render_heading(
        "Threat detection",
        "SMS Scanner",
        "Check a text message for signs of fraud, phishing, or social engineering.",
    )

    left, right = st.columns(
        [2.2, 1],
        gap="medium"
    )

    examples = {
        "Delivery scam": (
            "Delivery notice: Your package is on hold. "
            "Pay a redelivery fee of Rs. 250 within 24 hours "
            "to release it: https://parcel-update.example/confirm"
        ),

        "Bank impersonation": (
            "BANK ALERT: Your account has been suspended. "
            "Verify your identity immediately to restore access: "
            "https://secure-check.example/login"
        ),

        "Appointment reminder": (
            "Reminder: Your appointment is tomorrow at 10:30 AM. "
            "Reply YES to confirm or call our front desk to reschedule."
        ),

        "Ordinary conversation": (
            "Hey, I’m running a few minutes late. "
            "Can we meet at the café at 6:15 instead?"
        ),
    }

    with left:

        with st.container(border=True, key="card_0"):

            top_left, top_right = st.columns([1.4, 1])

            with top_left:

                st.markdown(
                    '<div class="fg-panel-title">Message to analyze</div>'
                    '<div class="fg-muted">Paste the full SMS for a more useful result.</div>',
                    unsafe_allow_html=True
                )

            with top_right:

                example_name = st.selectbox(
                    "Load an example",
                    ["Choose an example"] + list(examples),
                    label_visibility="collapsed"
                )

                if example_name != "Choose an example":

                    st.session_state.message_to_scan = examples[
                        example_name
                    ]

            st.markdown("**SMS content**")

            message = st.text_area(
                "SMS content",
                key="message_to_scan",
                height=190,
                max_chars=2000,
                placeholder="Paste or type an SMS message here…",
                label_visibility="collapsed",
            )

            st.markdown(
                f'<div style="text-align:right;color:#93a4ae;font-size:11px">'
                f'{len(message)} / 2,000 characters</div>',
                unsafe_allow_html=True,
            )

            st.divider()

            clear_col, scan_col = st.columns([1, 1])

            def clear_message() -> None:
                st.session_state.message_to_scan = ""

            with clear_col:

                st.button(
                    "Clear message",
                    width="stretch",
                    on_click=clear_message
                )

            with scan_col:

                scan_clicked = st.button(
                    "Analyze SMS",
                    type="primary",
                    width="stretch"
                )

            if scan_clicked:

                if not message.strip():

                    st.warning(
                        "Paste a message before starting the analysis."
                    )

                elif not BACKEND_READY or predict is None:

                    st.error(
                        "The ML backend is unavailable. "
                        "Check prediction.py and models/pipeline.joblib."
                    )

                else:

                    try:

                        result = predict(message.strip())

                        record = {
                            "id": datetime.now().strftime(
                                "%Y%m%d%H%M%S%f"
                            ),

                            "text": message.strip(),

                            "created_at": datetime.now(),

                            "label": result["label"],

                            "risk": result["risk"],

                            "probability": float(
                                result["probability"]
                            ),

                            "score": round(
                                float(result["probability"]) * 100
                            ),

                            "confidence": round(
                                max(
                                    float(result["probability"]),
                                    1 - float(result["probability"])
                                ) * 100
                            ),

                            "keywords": result.get(
                                "keywords",
                                []
                            ),

                            "drivers": result.get(
                                "drivers",
                                []
                            ),
                        }

                        st.session_state.scans.insert(
                            0,
                            record
                        )

                        st.session_state.selected_scan_id = (
                            record["id"]
                        )

                        go("Analysis Results")

                    except Exception as exc:

                        st.error(
                            f"Could not analyze this message: {exc}"
                        )

    with right:

        with st.container(border=True, key="card_1"):

            st.markdown(
                '<div class="fg-stat-icon">⬡</div>'

                '<div class="fg-panel-title">'
                'What the scanner checks</div>'

                '<div style="font-size:12px;line-height:1.9;'
                'color:#93a4ae;margin-top:12px">'

                '<div>✓ &nbsp; Suspicious links and payment requests</div>'

                '<div>✓ &nbsp; Requests for credentials or personal information</div>'

                '<div>✓ &nbsp; Urgent wording and social-engineering cues</div>'

                '<div>✓ &nbsp; Message patterns learned by the trained model</div>'

                '</div>'

                '<div class="fg-muted" style="border-top:1px solid #2a3b45;'
                'padding-top:13px;margin-top:18px;line-height:1.7">'

                'Analysis uses your local trained ML pipeline. '
                'Avoid pasting passwords, OTPs, or other private information.'

                '</div>',

                unsafe_allow_html=True,
            )


# -------------------------------------------------------------------
# ANALYSIS RESULTS
# -------------------------------------------------------------------

elif page == "Analysis Results":

    scan = current_scan()

    if scan is None:

        st.info(
            "No analysis is selected yet. Scan a message to view its results."
        )

        if st.button(
            "Open SMS Scanner",
            type="primary"
        ):
            go("SMS Scanner")

    else:

        col_head, col_back = st.columns([4, 1])

        with col_head:

            render_heading(
                "Threat detection",
                "Analysis Results",
                "Review the classification, risk level, and model indicators."
            )

        with col_back:

            if st.button(
                "← Back to scanner",
                width="stretch"
            ):
                go("SMS Scanner")

        is_fraud = scan["label"] == "Fraudulent"

        pill = "fraud" if is_fraud else "safe"

        score_color = (
            "#e47f7f"
            if is_fraud
            else "#76c79e"
        )

        main_col, side_col = st.columns(
            [2.2, 1],
            gap="medium"
        )

        with main_col:

            with st.container(border=True, key="card_2"):

                st.markdown(
                    f'<div style="display:flex;align-items:center;gap:12px">'

                    f'<div class="fg-stat-icon" '
                    f'style="font-size:22px;color:{score_color};margin:0">'
                    f'{"⚠" if is_fraud else "✓"}</div>'

                    f'<div>'
                    f'<div class="fg-panel-title">'
                    f'{"Potential fraud detected" if is_fraud else "No fraud detected by the model"}'
                    f'</div>'

                    f'<div class="fg-muted">'
                    f'Classification from the trained ML pipeline'
                    f'</div>'

                    f'</div>'

                    f'<div style="margin-left:auto">'
                    f'<span class="fg-pill {pill}">'
                    f'<span class="fg-dot"></span>'
                    f'{escape(scan["label"])}'
                    f'</span></div>'

                    f'</div>',

                    unsafe_allow_html=True,
                )

                st.write("")

                score_col, confidence_col = st.columns(2)

                with score_col:

                    st.markdown(
                        f'<div class="fg-stat-label">Fraud probability</div>'

                        f'<div class="fg-stat-value">'
                        f'{scan["score"]}'
                        f'<span style="font-size:14px;color:#93a4ae">'
                        f' / 100</span></div>'

                        f'<div class="fg-meter">'
                        f'<span style="width:{scan["score"]}%;'
                        f'background:{score_color}"></span></div>'

                        f'<div class="fg-muted">'
                        f'{escape(scan["risk"])} risk</div>',

                        unsafe_allow_html=True,
                    )

                with confidence_col:

                    st.markdown(
                        f'<div class="fg-stat-label">'
                        f'Model confidence indicator</div>'

                        f'<div class="fg-stat-value">'
                        f'{scan["confidence"]}'
                        f'<span style="font-size:14px;color:#93a4ae">'
                        f'%</span></div>'

                        f'<div class="fg-meter">'
                        f'<span style="width:{scan["confidence"]}%"></span>'
                        f'</div>'

                        f'<div class="fg-muted">'
                        f'Higher of the two class probabilities</div>',

                        unsafe_allow_html=True,
                    )

            with st.container(border=True, key="card_3"):

                st.markdown(
                    '<div class="fg-panel-title">'
                    'Suspicious phrases &amp; model indicators</div>'
                    '<div class="fg-muted">'
                    'Signals identified from the message.</div>',
                    unsafe_allow_html=True
                )

                keywords = scan.get("keywords", [])
                drivers = scan.get("drivers", [])

                if keywords or drivers:

                    if keywords:

                        st.markdown(
                            "**Detected warning terms**"
                        )

                        st.markdown(
                            " ".join(
                                f"`{escape(str(word))}`"
                                for word in keywords
                            )
                        )

                    if drivers:

                        st.markdown(
                            "**Words influencing the prediction**"
                        )

                        for word, contribution in drivers[:5]:

                            st.markdown(
                                f'<div class="fg-callout">'
                                f'<b>{escape(str(word))}</b>'
                                f'<span style="float:right;color:#e47f7f">'
                                f'+{float(contribution):.3f}</span>'
                                f'<div class="fg-muted">'
                                f'Removal of this word lowered the fraud '
                                f'probability by {float(contribution):.3f}.'
                                f'</div></div>',
                                unsafe_allow_html=True,
                            )

                else:

                    st.markdown(
                        '<div class="fg-empty">'
                        'The model did not return specific warning terms '
                        'for this message.</div>',
                        unsafe_allow_html=True
                    )

        with side_col:

            with st.container(border=True, key="card_4"):

                st.markdown(
                    '<div class="fg-panel-title">'
                    'Recommended action</div>',
                    unsafe_allow_html=True
                )

                if is_fraud:

                    st.markdown(
                        '<div class="fg-warning">'
                        'Do not reply, open links, or send payment. '
                        'Verify the sender through the organization’s '
                        'official app or a phone number you already trust.'
                        '</div>',
                        unsafe_allow_html=True
                    )

                else:

                    st.markdown(
                        '<div class="fg-success">'
                        'No fraud was identified by the model. '
                        'This does not guarantee that the message is safe. '
                        'Verify unexpected requests independently.'
                        '</div>',
                        unsafe_allow_html=True
                    )

                if st.button(
                    "Open scan history →",
                    width="stretch"
                ):
                    go("Scan History")

            with st.container(border=True, key="card_5"):

                st.markdown(
                    '<div class="fg-panel-title">'
                    'Original message</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div style="font-size:12px;line-height:1.8;'
                    f'color:#93a4ae;white-space:pre-wrap;'
                    f'overflow-wrap:anywhere">'
                    f'{escape(scan["text"])}</div>',
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f'<div class="fg-muted" style="border-top:1px solid #2a3b45;'
                    f'padding-top:10px;margin-top:12px">'
                    f'{scan["created_at"].strftime("%b %d, %Y · %I:%M %p")}'
                    f'</div>',
                    unsafe_allow_html=True
                )


# -------------------------------------------------------------------
# SCAN HISTORY
# -------------------------------------------------------------------

elif page == "Scan History":

    render_heading(
        "Workspace activity",
        "Scan History",
        "Search and revisit individual messages analyzed in this workspace.",
    )

    scans = st.session_state.scans

    filter_col, search_col = st.columns([1, 2])

    with filter_col:

        category = st.selectbox(
            "Classification",
            [
                "All classifications",
                "Legitimate",
                "Fraudulent"
            ]
        )

    with search_col:

        query = st.text_input(
            "Search messages",
            placeholder="Search message text, classification, or risk…"
        )

    filtered = scans

    if category != "All classifications":

        filtered = [
            s for s in filtered
            if s["label"] == category
        ]

    if query.strip():

        q = query.casefold().strip()

        filtered = [
            s for s in filtered
            if q in s["text"].casefold()
            or q in s["label"].casefold()
            or q in s["risk"].casefold()
        ]

    with st.container(border=True, key="card_6"):

        st.markdown(
            f'<div style="display:flex;justify-content:space-between;'
            f'gap:10px;align-items:center">'

            f'<div class="fg-panel-title">'
            f'Analyzed messages</div>'

            f'<div class="fg-muted">'
            f'Showing {len(filtered)} of {len(scans)} scans'
            f'</div></div>',

            unsafe_allow_html=True,
        )

        render_scan_rows(
            filtered,
            "history"
        )

        if scans:

            st.markdown(
                '<div class="fg-muted" style="border-top:1px solid #2a3b45;'
                'padding-top:12px">'
                'Scan history is stored for this Streamlit session. '
                'It resets when the session restarts.'
                '</div>',
                unsafe_allow_html=True
            )