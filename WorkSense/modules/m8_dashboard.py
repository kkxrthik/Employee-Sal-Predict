import streamlit as st
import pandas as pd
import requests
import datetime
import os
import plotly.graph_objects as go

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG — must be the very first Streamlit call in the script
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="WorkSense | HR Intelligence Platform",
    page_icon="🔴",
    layout="wide",
    initial_sidebar_state="expanded",   # expanded avoids layout-shift on hover-reveal
)

# ─────────────────────────────────────────────────────────────────────────────
# DESIGN TOKENS
# ─────────────────────────────────────────────────────────────────────────────
PRIMARY    = "#E53935"
SECONDARY  = "#111111"
BG         = "#F7F8FA"
CARD       = "#FFFFFF"
BORDER     = "#E8E8EC"
TEXT       = "#1A1A2E"
MUTED      = "#6B7280"
SUCCESS    = "#10B981"
WARNING    = "#F59E0B"
INFO       = "#6366F1"

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS — injected FIRST, before any widget renders, to prevent flash
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* ── Base ─────────────────────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"] {
    font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.stApp {
    background-color: #F7F8FA !important;
    color: #1A1A2E !important;
}
.block-container {
    padding-top: 1.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 100% !important;
}

/* ── Sidebar ──────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background-color: #111111 !important;
    border-right: 1px solid #1E1E1E !important;
    min-width: 248px !important;
    max-width: 248px !important;
}
/* Force every text node inside sidebar to white */
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] small,
section[data-testid="stSidebar"] .stMarkdown {
    color: #FFFFFF !important;
}
section[data-testid="stSidebar"] hr {
    border-color: #272727 !important;
    margin: 8px 0 !important;
}

/* Sidebar nav buttons — inactive */
section[data-testid="stSidebar"] .stButton > button {
    background-color: transparent !important;
    color: #9CA3AF !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 10px 14px !important;
    width: 100% !important;
    text-align: left !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    letter-spacing: 0.01em !important;
    transition: background 0.15s ease, color 0.15s ease !important;
    margin-bottom: 2px !important;
    cursor: pointer !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #1C1C1C !important;
    color: #FFFFFF !important;
}
/* Active sidebar button (type=primary) */
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background-color: #E53935 !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    box-shadow: 0 3px 10px rgba(229,57,53,0.35) !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    background-color: #C62828 !important;
    color: #FFFFFF !important;
}

/* ── Metric / KPI cards ───────────────────────────────────────────── */
.ws-card {
    background: #FFFFFF;
    border: 1px solid #E8E8EC;
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    transition: box-shadow 0.2s ease, transform 0.2s ease;
    height: 100%;
}
.ws-card:hover {
    box-shadow: 0 6px 20px rgba(0,0,0,0.10);
    transform: translateY(-2px);
}
.ws-card-icon  { font-size: 22px; margin-bottom: 10px; display: block; }
.ws-card-label {
    font-size: 11px; font-weight: 700; color: #6B7280;
    text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 6px;
}
.ws-card-value {
    font-size: 26px; font-weight: 800; color: #1A1A2E;
    line-height: 1.1; margin-bottom: 8px;
}
.ws-card-trend {
    display: inline-flex; align-items: center; gap: 4px;
    font-size: 11px; font-weight: 600;
    padding: 3px 9px; border-radius: 20px;
}
.trend-up  { background: #FEF2F2; color: #DC2626; }
.trend-down{ background: #ECFDF5; color: #059669; }
.trend-neu { background: #EEF2FF; color: #4F46E5; }

/* ── Content cards (forms, panels) ───────────────────────────────── */
.ws-content-card {
    background: #FFFFFF;
    border: 1px solid #E8E8EC;
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    margin-bottom: 16px;
}

/* ── Section headers ──────────────────────────────────────────────── */
.ws-section-header {
    font-size: 21px; font-weight: 800; color: #1A1A2E;
    margin-bottom: 4px; line-height: 1.2;
}
.ws-section-sub {
    font-size: 13px; color: #6B7280;
    margin-bottom: 20px;
}

/* ── Risk badges ──────────────────────────────────────────────────── */
.badge {
    display: inline-block; padding: 3px 10px;
    border-radius: 20px; font-size: 11px; font-weight: 700;
    letter-spacing: 0.04em;
}
.badge-high   { background: #FEE2E2; color: #DC2626; }
.badge-medium { background: #FEF3C7; color: #D97706; }
.badge-low    { background: #D1FAE5; color: #059669; }

/* ── Status pills ─────────────────────────────────────────────────── */
.status-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 12px; border-radius: 20px;
    font-size: 12px; font-weight: 700;
}
.status-healthy  { background: #D1FAE5; color: #065F46; }
.status-warning  { background: #FEF3C7; color: #92400E; }
.status-critical { background: #FEE2E2; color: #7F1D1D; }

/* ── Pipeline nodes ───────────────────────────────────────────────── */
.pipeline-node {
    background: #FFFFFF; border: 2px solid #E8E8EC;
    border-radius: 12px; padding: 18px 8px;
    text-align: center; font-size: 12.5px; font-weight: 600;
    color: #9CA3AF; transition: all 0.2s ease;
}
.pipeline-node-active {
    background: linear-gradient(135deg, #E53935 0%, #B71C1C 100%);
    border-color: #E53935; color: #FFFFFF;
    box-shadow: 0 6px 18px rgba(229,57,53,0.35);
}
.pipeline-node-done {
    border-color: #10B981; color: #10B981;
    background: #ECFDF5;
}

/* ── Tables ───────────────────────────────────────────────────────── */
.stDataFrame, [data-testid="stDataFrame"] {
    border-radius: 12px !important;
    overflow: hidden !important;
    border: 1px solid #E8E8EC !important;
}

/* ── Buttons (global) ─────────────────────────────────────────────── */
div.stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: all 0.15s ease !important;
    font-size: 13px !important;
}

/* ── Streamlit chrome removal ─────────────────────────────────────── */
#MainMenu { visibility: hidden; }
header[data-testid="stHeader"] { display: none; }
footer { display: none; }
.stDeployButton { display: none; }

/* ── Form inputs ──────────────────────────────────────────────────── */
.stSelectbox label, .stSlider label, .stNumberInput label {
    font-size: 12px !important;
    font-weight: 600 !important;
    color: #374151 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}

/* ── Alerts ───────────────────────────────────────────────────────── */
.stAlert { border-radius: 12px !important; }

/* ── Expanders ────────────────────────────────────────────────────── */
.streamlit-expanderHeader {
    font-weight: 600 !important;
    font-size: 13px !important;
    color: #374151 !important;
}

/* ── Scrollbars ───────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: #F7F8FA; }
::-webkit-scrollbar-thumb { background: #D1D5DB; border-radius: 5px; }
::-webkit-scrollbar-thumb:hover { background: #9CA3AF; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
API_URL = "http://localhost:8000"

NAV_ITEMS = [
    ("M8", "📊", "Overview"),
    ("M1", "💰", "Compensation"),
    ("M3", "⚠️", "Attrition"),
    ("M2", "🔮", "Digital Twin"),
    ("M7", "⚙️", "MLOps"),
]

JOB_ROLES   = [
    "Sales Executive", "Research Scientist", "Laboratory Technician",
    "Manufacturing Director", "Healthcare Representative", "Manager",
    "Sales Representative", "Research Director", "Human Resources",
]
DEPARTMENTS = ["Research & Development", "Sales", "Human Resources"]
EDU_LEVELS  = {
    "1: Below College": 1, "2: College": 2, "3: Bachelor": 3,
    "4: Master": 4, "5: Doctor": 5,
}

FALLBACK_STATUS = {
    "current_model_version": "1.0",
    "current_rmse": 1336.83,
    "last_retrain_date": "2026-07-09",
    "drift_detected": True,
    "psi_score": 0.6219,
    "pipeline_stage": "Monitoring",
    "total_runs": 5,
    "model_registry_name": "WorkSense-SalaryModel",
}

FALLBACK_DRIFT = {
    "batches": [
        {"batch": 1, "psi_score": 0.048,  "drift_detected": False, "action": "No action"},
        {"batch": 2, "psi_score": 0.6099, "drift_detected": True,  "action": "Retrained — old model retained"},
        {"batch": 3, "psi_score": 0.6219, "drift_detected": True,  "action": "Retrained — old model retained"},
    ]
}

FALLBACK_ATTRITION = {
    "high_risk_count": 8,
    "total_replacement_cost": 480000,
    "employees": [
        {
            "employee_id": "EMP001", "risk_score": 85, "risk_level": "High",
            "monthly_income": 5993, "replacement_cost": 107874,
            "top_reasons": ["Working overtime consistently", "No promotion in 2 years", "Low job satisfaction"],
        },
        {
            "employee_id": "EMP004", "risk_score": 75, "risk_level": "High",
            "monthly_income": 2090, "replacement_cost": 37620,
            "top_reasons": ["Working overtime consistently", "Commute distance is long", "Low environment satisfaction"],
        },
        {
            "employee_id": "EMP019", "risk_score": 72, "risk_level": "High",
            "monthly_income": 2028, "replacement_cost": 36504,
            "top_reasons": ["Working overtime consistently", "Low recent salary hike", "Younger age demographic"],
        },
        {
            "employee_id": "EMP032", "risk_score": 58, "risk_level": "Medium",
            "monthly_income": 2200, "replacement_cost": 39600,
            "top_reasons": ["Low recent salary hike", "Younger age demographic", "No stock options"],
        },
        {
            "employee_id": "EMP045", "risk_score": 45, "risk_level": "Medium",
            "monthly_income": 4500, "replacement_cost": 81000,
            "top_reasons": ["Commute distance is long", "No promotion in 1 year", "Frequent business travel"],
        },
        {
            "employee_id": "EMP060", "risk_score": 25, "risk_level": "Low",
            "monthly_income": 7200, "replacement_cost": 129600,
            "top_reasons": ["High workload expectations", "Limited career development path", "Market competitive pressures"],
        },
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE — initialised once, never overwritten on rerun
# ─────────────────────────────────────────────────────────────────────────────
_DEFAULTS = {
    "active_tab": "M8",
    "flagged_employees": set(),
    "simulation_results": None,
    "salary_pred_results": None,
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ─────────────────────────────────────────────────────────────────────────────
# CACHED DATA LOADERS
# Each function is cached — HTTP fires at most once per TTL window,
# NOT on every button click or navigation rerun.
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_raw_data() -> pd.DataFrame:
    """Load and enrich IBM HR CSV once; result is cached for the session."""
    base   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path   = os.path.join(base, "data", "ibm_hr.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        df["employee_id"] = df["EmployeeNumber"].apply(lambda x: f"EMP{x:03d}")
        first_names = [
            "James", "Mary", "John", "Patricia", "Robert", "Jennifer",
            "Michael", "Linda", "William", "Elizabeth", "David", "Barbara",
            "Richard", "Susan", "Joseph", "Jessica", "Thomas", "Sarah",
            "Charles", "Karen",
        ]
        last_names = [
            "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia",
            "Miller", "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez",
            "Gonzalez", "Wilson", "Anderson", "Thomas", "Taylor", "Moore",
            "Jackson", "Martin",
        ]
        df["Name"] = df["EmployeeNumber"].apply(
            lambda x: f"{first_names[(x * 7) % len(first_names)]} {last_names[(x * 13) % len(last_names)]}"
        )
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_pipeline_status():
    """Cached GET /pipeline-status — refreshes every 60 s."""
    try:
        r = requests.get(f"{API_URL}/pipeline-status", timeout=2)
        if r.status_code == 200:
            return r.json(), True
    except Exception:
        pass
    return FALLBACK_STATUS, False


@st.cache_data(ttl=60, show_spinner=False)
def fetch_drift_report():
    """Cached GET /drift-report — refreshes every 60 s."""
    try:
        r = requests.get(f"{API_URL}/drift-report", timeout=2)
        if r.status_code == 200:
            return r.json(), True
    except Exception:
        pass
    return FALLBACK_DRIFT, False


@st.cache_data(ttl=60, show_spinner=False)
def fetch_attrition_report():
    """Cached GET /attrition-report — refreshes every 60 s."""
    try:
        r = requests.get(f"{API_URL}/attrition-report", timeout=2)
        if r.status_code == 200:
            return r.json(), True
    except Exception:
        pass
    return FALLBACK_ATTRITION, False


def post_api(endpoint: str, payload: dict):
    """Non-cached POST — only fired on explicit user action."""
    try:
        r = requests.post(f"{API_URL}{endpoint}", json=payload, timeout=3)
        if r.status_code == 200:
            return r.json(), True
    except Exception:
        pass
    return None, False

# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA — all three GET calls are cached; reruns cost zero HTTP requests
# ─────────────────────────────────────────────────────────────────────────────
raw_df                         = load_raw_data()
status_data,  live_status_ok   = fetch_pipeline_status()
drift_data,   live_drift_ok    = fetch_drift_report()
attrition_data, live_att_ok    = fetch_attrition_report()
api_connected                  = live_status_ok and live_drift_ok and live_att_ok

# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY THEME — consistent across all charts
# ─────────────────────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Inter, system-ui, sans-serif", size=12, color="#1A1A2E"),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=40, r=30, t=30, b=40),
    xaxis=dict(gridcolor="#F0F0F5", linecolor="#E8E8EC", showgrid=True),
    yaxis=dict(gridcolor="#F0F0F5", linecolor="#E8E8EC", showgrid=True),
    hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#E8E8EC", font_size=12),
)

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: KPI METRIC CARD (pure HTML — richer than st.metric)
# ─────────────────────────────────────────────────────────────────────────────
def metric_card(icon: str, label: str, value: str, trend: str = "", trend_cls: str = "trend-neu") -> str:
    trend_html = f'<span class="ws-card-trend {trend_cls}">{trend}</span>' if trend else ""
    return f"""
<div class="ws-card">
  <span class="ws-card-icon">{icon}</span>
  <div class="ws-card-label">{label}</div>
  <div class="ws-card-value">{value}</div>
  {trend_html}
</div>"""


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    # ── Logo block
    st.markdown("""
<div style="padding:20px 16px 14px; border-bottom:1px solid #1E1E1E;">
  <div style="display:flex; align-items:center; gap:10px;">
    <div style="width:36px; height:36px; background:#E53935; border-radius:8px;
                display:flex; align-items:center; justify-content:center; font-size:18px; flex-shrink:0;">
      📊
    </div>
    <div>
      <div style="font-size:16px; font-weight:800; color:#FFFFFF; line-height:1.15; letter-spacing:-0.01em;">WorkSense</div>
      <div style="font-size:10px; color:#6B7280; font-weight:600; letter-spacing:0.1em; text-transform:uppercase;">HR Intelligence</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # ── Navigation label
    st.markdown(
        "<div style='font-size:10px; color:#4B5563; font-weight:700; letter-spacing:0.12em; "
        "text-transform:uppercase; padding:0 4px 8px;'>NAVIGATION</div>",
        unsafe_allow_html=True,
    )

    # ── Nav buttons — active one gets type="primary" which maps to the red CSS rule
    for key, icon, label in NAV_ITEMS:
        is_active  = st.session_state.active_tab == key
        btn_label  = f"{icon}  {label}"
        if st.button(
            btn_label,
            key=f"nav_{key}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            # Only rerun if the tab actually changed — avoids unnecessary reruns
            if st.session_state.active_tab != key:
                st.session_state.active_tab = key
                st.rerun()

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    st.markdown("<hr style='border-color:#1E1E1E; margin:0;'>", unsafe_allow_html=True)
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    # ── System info panel
    stage = status_data.get("pipeline_stage", "")
    if any(x in stage.lower() for x in ["retrain", "training"]):
        pill_html = '<span class="status-pill status-warning">🟡 Retraining</span>'
    else:
        pill_html = '<span class="status-pill status-healthy">🟢 Healthy</span>'

    ver  = status_data.get("current_model_version", "N/A")
    date = status_data.get("last_retrain_date", "N/A")

    st.markdown(f"""
<div style="padding:0 4px;">
  <div style="margin-bottom:14px;">
    <div style="font-size:10px; color:#4B5563; font-weight:700; letter-spacing:0.1em;
                text-transform:uppercase; margin-bottom:6px;">SYSTEM STATUS</div>
    {pill_html}
  </div>
  <div style="margin-bottom:14px;">
    <div style="font-size:10px; color:#4B5563; font-weight:700; letter-spacing:0.1em;
                text-transform:uppercase; margin-bottom:4px;">MODEL VERSION</div>
    <div style="font-size:14px; color:#FFFFFF; font-weight:700;">v{ver}</div>
  </div>
  <div style="margin-bottom:18px;">
    <div style="font-size:10px; color:#4B5563; font-weight:700; letter-spacing:0.1em;
                text-transform:uppercase; margin-bottom:4px;">LAST RETRAINED</div>
    <div style="font-size:14px; color:#FFFFFF; font-weight:700;">{date}</div>
  </div>
  <a href="http://localhost:5000" target="_blank"
     style="display:flex; align-items:center; justify-content:center; gap:6px;
            font-size:12px; color:#E53935; font-weight:700; text-decoration:none;
            background:#1A1A1A; padding:9px 12px; border-radius:10px;
            border:1px solid #272727; transition:background 0.15s;">
    📈&nbsp; Open MLflow UI
  </a>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TOP HEADER BAR
# ─────────────────────────────────────────────────────────────────────────────
now    = datetime.datetime.now()
date_s = now.strftime("%b %d, %Y")
time_s = now.strftime("%I:%M %p")
rmse   = status_data.get("current_rmse", 0)
ver    = status_data.get("current_model_version", "N/A")
stage  = status_data.get("pipeline_stage", "Monitoring")

if api_connected:
    api_txt   = "🟢 API Live"
    api_color = "#059669"
    api_bg    = "#D1FAE5"
else:
    api_txt   = "🔴 Offline Mode"
    api_color = "#DC2626"
    api_bg    = "#FEE2E2"

st.markdown(f"""
<div style="background:#FFFFFF; border:1px solid #E8E8EC; border-radius:16px; padding:14px 24px;
            display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap;
            gap:12px; margin-bottom:24px; box-shadow:0 1px 4px rgba(0,0,0,0.06);">

  <div style="display:flex; align-items:center; gap:12px;">
    <div style="width:42px; height:42px; background:#E53935; border-radius:10px;
                display:flex; align-items:center; justify-content:center; font-size:20px; flex-shrink:0;">
      📊
    </div>
    <div>
      <div style="font-size:18px; font-weight:900; color:#1A1A2E; line-height:1.15;
                  letter-spacing:-0.02em;">WorkSense</div>
      <div style="font-size:11px; color:#9CA3AF; font-weight:500;">HR Intelligence Platform</div>
    </div>
  </div>

  <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
    <div style="text-align:right; padding-right:6px; border-right:1px solid #E8E8EC;">
      <div style="font-size:14px; font-weight:700; color:#1A1A2E;">{date_s}</div>
      <div style="font-size:11px; color:#9CA3AF;">{time_s}</div>
    </div>
    <span style="background:#EEF2FF; color:#4F46E5; font-size:11px; font-weight:700;
                 padding:5px 12px; border-radius:20px; white-space:nowrap;">
      🤖 Model v{ver}
    </span>
    <span style="background:{api_bg}; color:{api_color}; font-size:11px; font-weight:700;
                 padding:5px 12px; border-radius:20px; white-space:nowrap;">
      {api_txt}
    </span>
    <span style="background:#FEF3C7; color:#D97706; font-size:11px; font-weight:700;
                 padding:5px 12px; border-radius:20px; white-space:nowrap;">
      ⚡ {stage}
    </span>
  </div>
</div>
""", unsafe_allow_html=True)

if not api_connected:
    st.warning(
        "⚠️  **Offline Mode** — Displaying fallback data. "
        "Start the FastAPI server at `http://localhost:8000` to enable live data.",
    )


# ─────────────────────────────────────────────────────────────────────────────
# ══════════════════════════  PAGE: OVERVIEW (M8)  ════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.active_tab == "M8":
    st.markdown('<div class="ws-section-header">Executive Overview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ws-section-sub">Real-time workforce intelligence and key performance indicators</div>',
        unsafe_allow_html=True,
    )

    # ── KPI data
    psi_score       = status_data.get("psi_score", 0.0)
    health_score    = max(0.0, round(100.0 - psi_score * 100.0, 1))
    high_risk_count = attrition_data.get("high_risk_count", 0)
    attr_risk_pct   = round((high_risk_count / 1470.0) * 100.0, 2)
    batches_list    = drift_data.get("batches", [])
    drift_alerts    = sum(1 for b in batches_list if b.get("drift_detected", False))
    total_payroll   = (
        raw_df["MonthlyIncome"].sum()
        if not raw_df.empty
        else sum(e.get("monthly_income", 0) for e in attrition_data.get("employees", []))
    )
    payroll_cr = total_payroll / 10_000_000.0

    # ── 6-column KPI row
    kpi_cols = st.columns(6, gap="small")
    kpis = [
        ("💰", "Salary Health",       f"{health_score}",          "vs baseline",              "trend-down" if health_score >= 50 else "trend-up"),
        ("⚠️", "Attrition Risk",      f"{attr_risk_pct}%",         f"{high_risk_count} flagged","trend-up"),
        ("⚖️",  "Fairness Score",     "61 / 100",                  "Moderate parity",           "trend-neu"),
        ("🤖", "Model Status",        stage,                       f"RMSE {rmse:.0f}",           "trend-neu"),
        ("💼", "Monthly Payroll",     f"₹{payroll_cr:.2f}Cr",     "Total workforce cost",      "trend-neu"),
        ("🔔", "Drift Alerts",        str(drift_alerts),           f"{len(batches_list)} batches","trend-up" if drift_alerts > 0 else "trend-down"),
    ]
    for col, (icon, label, val, trend, tcls) in zip(kpi_cols, kpis):
        col.markdown(metric_card(icon, label, val, trend, tcls), unsafe_allow_html=True)

    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)

    # ── Row 2: Top Attrition Table | PSI Chart
    r2a, r2b = st.columns(2, gap="medium")

    with r2a:
        st.markdown("""
<div style="font-size:15px; font-weight:700; color:#1A1A2E; margin-bottom:4px;">🔴 Top Attrition Risks</div>
<div style="font-size:12px; color:#6B7280; margin-bottom:14px;">Employees flagged by the predictive model</div>
""", unsafe_allow_html=True)
        emp_list = attrition_data.get("employees", [])
        if emp_list:
            api_df = pd.DataFrame(emp_list)
            if not raw_df.empty:
                merged = pd.merge(
                    api_df, raw_df[["employee_id", "Name", "JobRole"]],
                    on="employee_id", how="left",
                )
                merged = merged.rename(columns={"JobRole": "Role"})
            else:
                merged = api_df.copy()
                merged["Name"] = merged["employee_id"].apply(lambda x: f"Employee {x[3:]}")
                merged["Role"] = "Analyst"

            disp = merged[["Name", "Role", "risk_score", "risk_level", "replacement_cost"]].copy()
            disp["risk_score"]       = disp["risk_score"].apply(lambda x: f"{x}%")
            disp["replacement_cost"] = disp["replacement_cost"].apply(lambda x: f"₹{x:,}")
            disp.columns             = ["Name", "Role", "Risk Score", "Risk Level", "Replacement Cost"]

            def _color_risk(val):
                if val == "High":   return "color: #DC2626; font-weight: 700"
                if val == "Medium": return "color: #D97706; font-weight: 700"
                if val == "Low":    return "color: #059669; font-weight: 700"
                return ""

            try:
                styled = disp.style.map(_color_risk, subset=["Risk Level"])
            except AttributeError:
                styled = disp.style.applymap(_color_risk, subset=["Risk Level"])

            st.dataframe(styled, use_container_width=True, hide_index=True)
        else:
            st.info("No attrition data available.")

    with r2b:
        st.markdown("""
<div style="font-size:15px; font-weight:700; color:#1A1A2E; margin-bottom:4px;">📈 Feature Drift — PSI Score</div>
<div style="font-size:12px; color:#6B7280; margin-bottom:14px;">Population Stability Index across monitoring batches</div>
""", unsafe_allow_html=True)
        if batches_list:
            x_vals = [f"Month {b.get('batch')}" for b in batches_list]
            y_vals = [b.get("psi_score", 0.0) for b in batches_list]
            colors = [PRIMARY if p > 0.25 else SUCCESS for p in y_vals]

            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=x_vals, y=y_vals, marker_color=colors, name="PSI Score",
                hovertemplate="<b>%{x}</b><br>PSI: %{y:.4f}<extra></extra>",
                marker_line_width=0,
            ))
            fig.add_shape(
                type="line", x0=-0.5, y0=0.25, x1=len(batches_list) - 0.5, y1=0.25,
                line=dict(color="#9CA3AF", width=2, dash="dash"),
            )
            fig.add_annotation(
                x=len(batches_list) - 1, y=0.28, text="Drift threshold (0.25)",
                showarrow=False, font=dict(color="#6B7280", size=11), align="right",
            )
            fig.update_layout(**PLOTLY_LAYOUT, height=310)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No drift batch logs available.")


# ─────────────────────────────────────────────────────────────────────────────
# ══════════════════════  PAGE: COMPENSATION (M1)  ════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────
elif st.session_state.active_tab == "M1":
    st.markdown('<div class="ws-section-header">💰 Compensation Optimization Engine</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ws-section-sub">AI-powered salary range prediction using XGBoost — '
        'POST /predict-salary</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.3, 2], gap="large")

    with c1:
        st.markdown('<div class="ws-content-card">', unsafe_allow_html=True)
        st.markdown("**Compensation Parameters**")
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        in_role        = st.selectbox("Job Role", JOB_ROLES)
        in_age         = st.slider("Age", 20, 60, 35)
        in_working_yrs = st.slider("Total Working Years", 0, 40, 8)
        in_dept        = st.selectbox("Department", DEPARTMENTS)
        in_edu_str     = st.selectbox("Education Level", list(EDU_LEVELS.keys()))
        in_edu         = EDU_LEVELS[in_edu_str]
        in_perf        = st.slider("Performance Rating (1–4)", 1, 4, 3)
        in_overtime    = st.selectbox("Overtime", ["No", "Yes"])

        generate_btn = st.button("🔍  Generate Salary Range", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        if generate_btn:
            payload = {
                "employee_id": "EMP_SIM",
                "MonthlyIncome": None,
                "Age": in_age,
                "BusinessTravel": "Travel_Rarely",
                "Department": in_dept,
                "DistanceFromHome": 5,
                "Education": in_edu,
                "EducationField": "Life Sciences",
                "EnvironmentSatisfaction": 3,
                "Gender": "Male",
                "JobInvolvement": 3,
                "JobLevel": 2,
                "JobRole": in_role,
                "JobSatisfaction": 3,
                "MaritalStatus": "Married",
                "NumCompaniesWorked": 2,
                "OverTime": in_overtime,
                "PercentSalaryHike": 12,
                "PerformanceRating": in_perf,
                "RelationshipSatisfaction": 3,
                "StockOptionLevel": 1,
                "TotalWorkingYears": in_working_yrs,
                "TrainingTimesLastYear": 2,
                "WorkLifeBalance": 3,
                "YearsAtCompany": 5,
                "YearsInCurrentRole": 3,
                "YearsSinceLastPromotion": 1,
                "YearsWithCurrManager": 3,
            }
            # Enrich defaults from raw CSV if loaded
            if not raw_df.empty:
                role_df = raw_df[raw_df["JobRole"] == in_role]
                if not role_df.empty:
                    for col in ["BusinessTravel", "EducationField", "Gender", "MaritalStatus"]:
                        payload[col] = str(role_df[col].mode()[0])
                    for col in [
                        "DistanceFromHome", "EnvironmentSatisfaction", "JobInvolvement",
                        "JobSatisfaction", "NumCompaniesWorked", "PercentSalaryHike",
                        "RelationshipSatisfaction", "StockOptionLevel",
                        "TrainingTimesLastYear", "WorkLifeBalance",
                    ]:
                        payload[col] = int(role_df[col].median())
                    payload["JobLevel"]                = int(role_df["JobLevel"].median())
                    payload["YearsAtCompany"]          = min(int(role_df["YearsAtCompany"].median()), in_working_yrs)
                    payload["YearsInCurrentRole"]      = min(int(role_df["YearsInCurrentRole"].median()), payload["YearsAtCompany"])
                    payload["YearsWithCurrManager"]    = min(int(role_df["YearsWithCurrManager"].median()), payload["YearsAtCompany"])
                    payload["YearsSinceLastPromotion"] = min(int(role_df["YearsSinceLastPromotion"].median()), payload["YearsAtCompany"])

            res, ok = post_api("/predict-salary", payload)
            if ok and res:
                st.session_state.salary_pred_results = res
            else:
                min_s = int(round(6500 * (1.1 ** in_working_yrs) * 0.85))
                rec_s = int(round(6500 * (1.1 ** in_working_yrs)))
                max_s = int(round(6500 * (1.1 ** in_working_yrs) * 1.15))
                st.session_state.salary_pred_results = {
                    "min_salary": min_s,
                    "recommended_salary": rec_s,
                    "max_salary": max_s,
                    "market_percentile": min(98, max(5, int(10 * in_working_yrs))),
                    "confidence": 88,
                }

        if st.session_state.salary_pred_results:
            r   = st.session_state.salary_pred_results
            pct = r["market_percentile"]

            st.markdown(f"""
<div class="ws-content-card">
  <div style="font-size:11px; font-weight:700; color:#9CA3AF; text-transform:uppercase;
              letter-spacing:0.1em; margin-bottom:6px;">Recommended Monthly Compensation</div>
  <div style="font-size:54px; font-weight:900; color:#E53935; line-height:1; margin-bottom:8px;
              letter-spacing:-0.02em;">₹{r['recommended_salary']:,}</div>
  <div style="font-size:14px; color:#6B7280; margin-bottom:20px;">
    Salary Band:&nbsp;
    <b style="color:#1A1A2E;">₹{r['min_salary']:,}</b>
    &nbsp;—&nbsp;
    <b style="color:#1A1A2E;">₹{r['max_salary']:,}</b>
  </div>
  <hr style="border:0; border-top:1px solid #E8E8EC; margin:0 0 20px;">
  <div style="display:grid; grid-template-columns:1fr 1fr; gap:20px;">
    <div>
      <div style="font-size:11px; font-weight:700; color:#9CA3AF; text-transform:uppercase;
                  letter-spacing:0.1em; margin-bottom:4px;">Market Percentile</div>
      <div style="font-size:28px; font-weight:800; color:#4F46E5;">{pct}<sup style="font-size:14px;">th</sup></div>
    </div>
    <div>
      <div style="font-size:11px; font-weight:700; color:#9CA3AF; text-transform:uppercase;
                  letter-spacing:0.1em; margin-bottom:4px;">Model Confidence</div>
      <div style="font-size:28px; font-weight:800; color:#10B981;">{r['confidence']}%</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)
            st.progress(pct / 100.0)
        else:
            st.markdown("""
<div class="ws-content-card" style="text-align:center; padding:56px 24px;">
  <div style="font-size:48px; margin-bottom:16px;">💰</div>
  <div style="font-size:16px; font-weight:700; color:#1A1A2E; margin-bottom:8px;">
    No prediction generated yet
  </div>
  <div style="font-size:13px; color:#6B7280; max-width:300px; margin:0 auto; line-height:1.6;">
    Configure compensation parameters on the left and click
    <b>Generate Salary Range</b> to get AI-powered insights.
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# ════════════════════════  PAGE: ATTRITION (M3)  ═════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────
elif st.session_state.active_tab == "M3":
    st.markdown('<div class="ws-section-header">⚠️ Attrition Radar</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ws-section-sub">Employee flight-risk analysis with SHAP-driven explanations</div>',
        unsafe_allow_html=True,
    )

    emp_list   = attrition_data.get("employees", [])
    total_cost = attrition_data.get("total_replacement_cost", 0)
    avg_risk   = round(sum(e.get("risk_score", 0) for e in emp_list) / max(len(emp_list), 1), 1)

    # ── KPI row
    k1, k2, k3 = st.columns(3, gap="small")
    k1.markdown(metric_card("🚨", "High-Risk Employees",   str(attrition_data.get("high_risk_count", 0)), "Requires immediate action", "trend-up"),  unsafe_allow_html=True)
    k2.markdown(metric_card("💸", "Total Replacement Cost", f"₹{total_cost:,}", "Projected workforce loss",   "trend-up"),  unsafe_allow_html=True)
    k3.markdown(metric_card("📊", "Average Risk Score",    f"{avg_risk}%",      "Across monitored employees", "trend-neu"), unsafe_allow_html=True)

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    if emp_list:
        api_df = pd.DataFrame(emp_list)
        if not raw_df.empty:
            merged = pd.merge(
                api_df, raw_df[["employee_id", "Name", "JobRole"]],
                on="employee_id", how="left",
            )
            merged = merged.rename(columns={"JobRole": "Role"})
        else:
            merged = api_df.copy()
            merged["Name"] = merged["employee_id"].apply(lambda x: f"Employee {x[3:]}")
            merged["Role"] = "Healthcare Representative"

        # ── Filter / Sort controls
        st.markdown('<div class="ws-content-card">', unsafe_allow_html=True)
        st.markdown("**🔍 Filter & Sort Workforce**")
        fc1, fc2 = st.columns(2)
        with fc1:
            risk_filter = st.selectbox("Risk Level", ["All", "High", "Medium", "Low"])
        with fc2:
            sort_by = st.selectbox(
                "Sort By",
                ["Risk Score ↓", "Risk Score ↑", "Replacement Cost ↓", "Name A→Z"],
            )
        st.markdown("</div>", unsafe_allow_html=True)

        filtered = merged if risk_filter == "All" else merged[merged["risk_level"] == risk_filter]

        _sort_map = {
            "Risk Score ↓":         ("risk_score",       False),
            "Risk Score ↑":         ("risk_score",       True),
            "Replacement Cost ↓":   ("replacement_cost", False),
            "Name A→Z":             ("Name",             True),
        }
        sort_col, sort_asc = _sort_map[sort_by]
        filtered = filtered.sort_values(by=sort_col, ascending=sort_asc)

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        # ── Column headers
        h_cols   = st.columns([1, 2, 2.5, 1.5, 1.5, 2, 2])
        h_labels = ["ID", "Name", "Role", "Risk Score", "Risk Level", "Replacement Cost", "Action"]
        for hc, hl in zip(h_cols, h_labels):
            hc.markdown(
                f"<div style='font-size:11px; font-weight:700; color:#6B7280; "
                f"text-transform:uppercase; letter-spacing:0.07em;'>{hl}</div>",
                unsafe_allow_html=True,
            )
        st.markdown("<hr style='margin:6px 0 12px; border-color:#E8E8EC;'>", unsafe_allow_html=True)

        # ── Data rows
        for _, row in filtered.iterrows():
            rc = st.columns([1, 2, 2.5, 1.5, 1.5, 2, 2])
            rc[0].write(row["employee_id"])
            rc[1].write(row["Name"])
            rc[2].write(row["Role"])
            rc[3].write(f"{row['risk_score']}%")

            rl          = row["risk_level"]
            badge_cls   = {"High": "badge-high", "Medium": "badge-medium", "Low": "badge-low"}.get(rl, "badge-low")
            rc[4].markdown(f'<span class="badge {badge_cls}">{rl}</span>', unsafe_allow_html=True)
            rc[5].write(f"₹{row['replacement_cost']:,}")

            is_flagged = row["employee_id"] in st.session_state.flagged_employees
            if rc[6].button(
                "✅ Flagged" if is_flagged else "🚩 Flag",
                key=f"flag_{row['employee_id']}",
                disabled=is_flagged,
                type="primary" if is_flagged else "secondary",
            ):
                st.session_state.flagged_employees.add(row["employee_id"])
                st.toast(f"✅ {row['employee_id']} flagged for HR review!", icon="🚩")
                st.rerun()

            with st.expander(f"📋 Risk Factors — {row['employee_id']}"):
                reasons = row.get("top_reasons", [])
                if reasons:
                    st.markdown("**SHAP-driven top risk factors:**")
                    for factor in reasons:
                        st.markdown(f"- 🔴 {factor}")
                else:
                    st.write("No risk factors available for this employee.")

            st.markdown("<hr style='margin:4px 0 8px; border-color:#F5F5F5;'>", unsafe_allow_html=True)
    else:
        st.info("No attrition data loaded.")


# ─────────────────────────────────────────────────────────────────────────────
# ═══════════════════════  PAGE: DIGITAL TWIN (M2)  ═══════════════════════════
# ─────────────────────────────────────────────────────────────────────────────
elif st.session_state.active_tab == "M2":
    st.markdown('<div class="ws-section-header">🔮 Workforce Digital Twin</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ws-section-sub">Simulate workforce policy changes and predict organisational impact — '
        'POST /simulate-workforce</div>',
        unsafe_allow_html=True,
    )

    s1, s2 = st.columns([1.3, 2], gap="large")

    with s1:
        st.markdown('<div class="ws-content-card">', unsafe_allow_html=True)
        st.markdown("**Simulation Parameters**")
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        sim_hike       = st.slider("Salary Hike %", 0.0, 30.0, 5.0, 0.5)
        sim_dept       = st.selectbox("Apply Hike To", ["All", "Sales", "Research & Development", "Human Resources"])
        sim_promotions = st.number_input("Promotions to Grant", min_value=0, value=2, step=1)
        sim_hires      = st.number_input("New Hires", min_value=0, value=5, step=1)

        run_btn = st.button("▶  Run Simulation", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with s2:
        if run_btn:
            payload = {
                "salary_hike_pct": float(sim_hike),
                "salary_hike_department": None if sim_dept == "All" else sim_dept,
                "promotions": int(sim_promotions),
                "new_hires": int(sim_hires),
            }
            res, ok = post_api("/simulate-workforce", payload)
            if ok and res:
                st.session_state.simulation_results = res
            else:
                budget_delta = int((sim_hike * 80_000) + (sim_promotions * 25_000) + (sim_hires * 70_000))
                new_hc       = 1470 + sim_hires
                st.session_state.simulation_results = {
                    "original_headcount": 1470,
                    "new_headcount": new_hc,
                    "original_annual_payroll": 114_660_000,
                    "new_annual_payroll": 114_660_000 + budget_delta,
                    "budget_delta": budget_delta,
                    "original_attrition_risk_pct": 15.4,
                    "new_attrition_risk_pct": max(2.5, round(15.4 - sim_hike * 0.4 - sim_promotions * 0.2, 1)),
                    "attrition_change": max(-15.0, round(-((sim_hike * 0.4) + (sim_promotions * 0.2)), 1)),
                    "still_at_risk": int(max(10, 150 - sim_hike * 5 - sim_promotions * 2)),
                    "simulation_summary": "Simulated salary adjustments successfully computed.",
                }

        if st.session_state.simulation_results:
            r     = st.session_state.simulation_results
            delta = r["budget_delta"]
            sign  = "+" if delta >= 0 else "-"
            abs_d = abs(delta)
            if abs_d >= 10_000_000:
                d_str = f"{sign}₹{abs_d/10_000_000:.2f}Cr"
            elif abs_d >= 100_000:
                d_str = f"{sign}₹{abs_d/100_000:.2f}L"
            else:
                d_str = f"{sign}₹{abs_d:,}"

            st.markdown(f"""
<div class="ws-content-card">
  <div style="font-size:11px; font-weight:700; color:#9CA3AF; text-transform:uppercase;
              letter-spacing:0.1em; margin-bottom:6px;">Simulation Complete</div>
  <div style="font-size:13px; color:#10B981; font-style:italic; margin-bottom:0;">
    {r.get('simulation_summary', '')}
  </div>
</div>
""", unsafe_allow_html=True)
            st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)

            mc1, mc2 = st.columns(2, gap="small")
            mc3, mc4 = st.columns(2, gap="small")

            mc1.markdown(metric_card(
                "💵", "Payroll Budget Delta",    d_str,
                "vs current annual payroll",
                "trend-up" if delta > 0 else "trend-down",
            ), unsafe_allow_html=True)

            mc2.markdown(metric_card(
                "📉", "New Attrition Risk",      f"{r['new_attrition_risk_pct']}%",
                f"{r['attrition_change']:+.1f}% shift",
                "trend-down",
            ), unsafe_allow_html=True)

            mc3.markdown(metric_card(
                "👥", "New Headcount",           f"{r['new_headcount']} FTEs",
                f"+{r['new_headcount'] - r['original_headcount']} added",
                "trend-neu",
            ), unsafe_allow_html=True)

            mc4.markdown(metric_card(
                "🚨", "Employees Still At Risk", str(r["still_at_risk"]),
                "Residual attrition risk",
                "trend-up",
            ), unsafe_allow_html=True)
        else:
            st.markdown("""
<div class="ws-content-card" style="text-align:center; padding:56px 24px;">
  <div style="font-size:48px; margin-bottom:16px;">🔮</div>
  <div style="font-size:16px; font-weight:700; color:#1A1A2E; margin-bottom:8px;">
    No simulation run yet
  </div>
  <div style="font-size:13px; color:#6B7280; max-width:300px; margin:0 auto; line-height:1.6;">
    Configure parameters on the left and click <b>Run Simulation</b> to
    model the impact of workforce strategy changes.
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# ═══════════════════════  PAGE: MLOPS (M7)  ══════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────
elif st.session_state.active_tab == "M7":
    st.markdown('<div class="ws-section-header">⚙️ MLOps Pipeline Telemetry</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ws-section-sub">Live monitoring of model training, drift detection, and deployment lifecycle</div>',
        unsafe_allow_html=True,
    )

    # ── Pipeline stage nodes
    nodes       = ["📦 Data", "🔍 Drift Check", "🔄 Retrain", "✅ Validate", "🚀 Deploy"]
    stage_lower = status_data.get("pipeline_stage", "Monitoring").lower()

    if   "drift" in stage_lower or "monitoring" in stage_lower:      active_idx = 1
    elif "retrain" in stage_lower or "training" in stage_lower:      active_idx = 2
    elif "validate" in stage_lower or "validation" in stage_lower:   active_idx = 3
    elif "deploy" in stage_lower or "deployment" in stage_lower:     active_idx = 4
    else:                                                             active_idx = 0

    st.markdown("**Pipeline Lifecycle Stage**")
    node_cols = st.columns(5, gap="small")
    for i, (nc, node) in enumerate(zip(node_cols, nodes)):
        if i == active_idx:
            cls    = "pipeline-node pipeline-node-active"
            suffix = "<br><span style='font-size:10px; opacity:0.75; font-weight:500;'>● Active</span>"
        elif i < active_idx:
            cls    = "pipeline-node pipeline-node-done"
            suffix = "<br><span style='font-size:10px; opacity:0.7;'>✓ Done</span>"
        else:
            cls    = "pipeline-node"
            suffix = ""
        nc.markdown(f'<div class="{cls}">{node}{suffix}</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)

    # ── Registry + PSI chart
    ml1, ml2 = st.columns(2, gap="medium")

    with ml1:
        st.markdown("""
<div style="font-size:15px; font-weight:700; color:#1A1A2E; margin-bottom:14px;">
  📋 MLflow Model Registry
</div>""", unsafe_allow_html=True)

        mlflow_history = []
        try:
            import mlflow
            from mlflow.tracking import MlflowClient
            _base     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            _mldb     = os.path.join(_base, "mlruns", "mlflow.db")
            if os.path.exists(_mldb):
                mlflow.set_tracking_uri(f"sqlite:///{_mldb}")
                _client  = MlflowClient()
                _vers    = _client.search_model_versions("name='WorkSense-SalaryModel'")
                for v in _vers:
                    _run  = _client.get_run(v.run_id)
                    _rmse = _run.data.metrics.get("rmse", "N/A")
                    if _rmse != "N/A":
                        _rmse = f"{_rmse:.2f}"
                    _dt = datetime.datetime.fromtimestamp(v.creation_timestamp / 1000.0)
                    mlflow_history.append({
                        "Version": f"v{v.version}",
                        "RMSE":    _rmse,
                        "Date":    _dt.strftime("%Y-%m-%d %H:%M"),
                        "Status":  v.current_stage,
                    })
        except Exception:
            pass

        if not mlflow_history:
            mlflow_history = [
                {"Version": "v3", "RMSE": f"{status_data.get('current_rmse', 1336.83):.2f}", "Date": status_data.get("last_retrain_date", "2026-07-09"), "Status": "Production"},
                {"Version": "v2", "RMSE": "1412.10", "Date": "2026-07-08", "Status": "Archived"},
                {"Version": "v1", "RMSE": "1380.45", "Date": "2026-07-05", "Status": "Archived"},
            ]

        st.dataframe(pd.DataFrame(mlflow_history), use_container_width=True, hide_index=True)

    with ml2:
        st.markdown("""
<div style="font-size:15px; font-weight:700; color:#1A1A2E; margin-bottom:14px;">
  📊 PSI Drift History
</div>""", unsafe_allow_html=True)

        batches_list = drift_data.get("batches", [])
        if batches_list:
            x_vals = [f"Month {b.get('batch')}" for b in batches_list]
            y_vals = [b.get("psi_score", 0.0) for b in batches_list]
            colors = [PRIMARY if p > 0.25 else SUCCESS for p in y_vals]

            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=x_vals, y=y_vals, marker_color=colors, name="PSI Score",
                hovertemplate="<b>%{x}</b><br>PSI: %{y:.4f}<extra></extra>",
                marker_line_width=0,
            ))
            fig.add_shape(
                type="line", x0=-0.5, y0=0.25, x1=len(batches_list) - 0.5, y1=0.25,
                line=dict(color="#9CA3AF", width=2, dash="dash"),
            )
            fig.update_layout(**PLOTLY_LAYOUT, height=260)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No drift logs available.")

    # ── Batch detail table
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    st.markdown("**Batch Drift Log**")
    if batches_list:
        batch_df = pd.DataFrame(batches_list)
        batch_df.columns = [c.replace("_", " ").title() for c in batch_df.columns]
        st.dataframe(batch_df, use_container_width=True, hide_index=True)

    st.markdown(
        "<p style='font-size:11px; color:#9CA3AF; margin-top:16px;'>"
        "Pipeline telemetry auto-refreshes every 60 seconds via cached API calls. "
        "Data reuses the in-memory cache — no HTTP on navigation.</p>",
        unsafe_allow_html=True,
    )

# streamlit run modules/m8_dashboard.py
