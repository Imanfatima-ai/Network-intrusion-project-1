from pathlib import Path
import html
import sqlite3

import pandas as pd
import plotly.express as px
import streamlit as st
from huggingface_hub import hf_hub_download

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "processed" / "network_intrusion.db"
TABLE = "network_traffic"

CHART_LIMIT = 10_000
FEATURES = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Packet Length Mean",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Packet Length Std",
    "Flow IAT Mean",
]

COLORS = {
    "blue": "#318BFF",
    "cyan": "#22D3EE",
    "green": "#22C55E",
    "orange": "#F59E0B",
    "red": "#F05252",
    "purple": "#A78BFA",
    "muted": "#91A4BD",
}

PLOT_LAYOUT = {
    "template": "plotly_dark",
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {"color": "#DCE7F5", "family": "Inter, Arial, sans-serif"},
    "margin": {"l": 12, "r": 12, "t": 45, "b": 12},
    "legend": {"orientation": "h", "y": 1.12, "x": 0},
}


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NIDS | Security Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 3. CUSTOM THEME
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --nids-bg: #070D19;
        --nids-panel: #0D1728;
        --nids-panel-2: #101D31;
        --nids-border: rgba(148, 171, 204, 0.13);
        --nids-text: #E6EEF9;
        --nids-muted: #91A4BD;
        --nids-blue: #318BFF;
        --nids-table-bg: linear-gradient(135deg, #14263D 0%, #192A42 52%, #20263D 100%);
        --nids-table-border: rgba(111, 155, 211, 0.25);
    }

    .stApp {
        background:
            radial-gradient(ellipse at 15% 0%, rgba(24, 73, 132, .18), transparent 34%),
            linear-gradient(135deg, #070D19 0%, #091323 55%, #08101E 100%);
        color: var(--nids-text);
    }

    [data-testid="stHeader"] {
        background: rgba(7, 13, 25, .78);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0A1221 0%, #0B1525 100%);
        border-right: 1px solid var(--nids-border);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.2rem;
    }

    .block-container {
        max-width: 1600px;
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }

    h1, h2, h3 {
        color: #F2F6FC !important;
        letter-spacing: -0.025em;
    }

    p, label, .stMarkdown {
        color: #C8D5E6;
    }

    .brand {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 7px 5px 17px 5px;
    }

    .brand-icon {
        width: 38px;
        height: 38px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: linear-gradient(135deg, #2879F6, #1648A8);
        box-shadow: 0 6px 24px rgba(49, 139, 255, .25);
        font-size: 20px;
    }

    .brand-name {
        font-size: 19px;
        font-weight: 800;
        color: #F4F8FF;
        letter-spacing: .02em;
    }

    .brand-sub {
        color: #8194AE;
        font-size: 11px;
        margin-top: -2px;
    }

    .eyebrow {
        color: #65A9FF;
        text-transform: uppercase;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: .13em;
        margin-bottom: 7px;
    }

    .hero-title {
        font-size: clamp(25px, 3vw, 34px);
        line-height: 1.15;
        font-weight: 800;
        color: #F4F8FF;
        margin: 0;
    }

    .hero-copy {
        color: #9FB1C9;
        font-size: 14px;
        margin-top: 8px;
        margin-bottom: 0;
    }

    .hero-panel {
        border: 1px solid rgba(89, 151, 235, .22);
        border-radius: 18px;
        padding: 23px 25px;
        margin-bottom: 20px;
        background:
            radial-gradient(circle at 90% 15%, rgba(40, 119, 235, .22), transparent 35%),
            linear-gradient(115deg, rgba(17, 39, 69, .96), rgba(12, 25, 44, .96));
        box-shadow: 0 12px 35px rgba(0, 0, 0, .16);
    }

    .section-kicker {
        color: #83A0C3;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: .12em;
        font-weight: 800;
        margin-bottom: 5px;
    }

    /* Colorful stMetric cards across subpages */
    div[data-testid="stMetric"] {
        border: 1px solid rgba(255, 255, 255, 0.16) !important;
        border-radius: 12px !important;
        padding: 14px 16px !important;
        min-height: 102px !important;
        box-shadow: 0 7px 18px rgba(0, 0, 0, 0.22) !important;
    }

    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-of-type(1) div[data-testid="stMetric"] {
        background: linear-gradient(130deg, #287FE9, #2454C5) !important;
    }

    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-of-type(2) div[data-testid="stMetric"] {
        background: linear-gradient(130deg, #17A86D, #07834F) !important;
    }

    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-of-type(3) div[data-testid="stMetric"] {
        background: linear-gradient(130deg, #F05262, #C92845) !important;
    }

    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-of-type(4) div[data-testid="stMetric"] {
        background: linear-gradient(130deg, #9B4CE0, #7133B9) !important;
    }

    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] * {
        color: rgba(255, 255, 255, 0.9) !important;
        font-size: 11px !important;
        font-weight: 800 !important;
        letter-spacing: 0.06em !important;
    }

    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] * {
        color: #FFFFFF !important;
        font-size: clamp(20px, 1.9vw, 26px) !important;
        font-weight: 850 !important;
    }

    div[data-testid="stMetricDelta"],
    div[data-testid="stMetricDelta"] * {
        color: rgba(255, 255, 255, 0.85) !important;
        font-size: 11px !important;
    }

    div[data-testid="stPlotlyChart"] {
        background: linear-gradient(145deg, rgba(16, 29, 49, .94), rgba(11, 22, 38, .94));
        border: 1px solid var(--nids-border);
        border-radius: 15px;
        padding: 9px 9px 2px 9px;
    }

    /* Unified dark table styling across all pages */
    div[data-testid="stDataFrame"],
    div[data-testid="stDataFrame"] > div,
    [data-testid="stDataFrameResizable"] {
        background: var(--nids-table-bg) !important;
        border: 1px solid var(--nids-table-border) !important;
        border-radius: 12px !important;
        overflow: hidden !important;
        box-shadow: 0 9px 24px rgba(0, 0, 0, 0.20) !important;
    }

    [data-testid="stDataFrame"] [role="columnheader"] {
        background: linear-gradient(90deg, #263D5A, #2B3856) !important;
        color: #BBD0EA !important;
        font-size: 10px !important;
        font-weight: 800 !important;
        letter-spacing: .075em !important;
        border-bottom: 1px solid rgba(125, 169, 222, .28) !important;
    }

    [data-testid="stDataFrame"] [role="gridcell"] {
        background: rgba(30, 48, 72, .66) !important;
        color: #E7EFFB !important;
        font-size: 11px !important;
        border-bottom: 1px solid rgba(133, 164, 204, .12) !important;
    }

    [data-testid="stDataFrame"] [role="row"]:nth-child(even) [role="gridcell"] {
        background: rgba(40, 58, 83, .58) !important;
    }

    [data-testid="stDataFrame"] [role="row"]:hover [role="gridcell"] {
        background: rgba(49, 139, 255, .17) !important;
    }

    .status-card {
        border: 1px solid rgba(34, 197, 94, .22);
        background: rgba(22, 101, 52, .12);
        border-radius: 12px;
        padding: 12px 13px;
        color: #A7F3D0;
        font-size: 12px;
    }

    .small-muted {
        color: #8194AE;
        font-size: 11px;
    }

    .stButton > button, .stDownloadButton > button {
        border-radius: 9px;
        border: 1px solid rgba(49, 139, 255, .35);
        background: rgba(49, 139, 255, .12);
        color: #DCEBFF;
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #318BFF;
        background: rgba(49, 139, 255, .22);
        color: white;
    }

    [data-testid="stSelectbox"], [data-testid="stMultiSelect"],
    [data-testid="stTextInput"], [data-testid="stNumberInput"] {
        border-radius: 10px;
    }

    hr {
        border-color: rgba(148, 171, 204, .13);
    }

    /* Reference-inspired dashboard shell */
    .stApp {
        background:
            radial-gradient(ellipse at 83% 0%, rgba(103, 57, 117, .16), transparent 30%),
            radial-gradient(ellipse at 5% 0%, rgba(34, 105, 190, .17), transparent 34%),
            linear-gradient(135deg, #101A2B 0%, #111C2D 52%, #17182A 100%);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111D30 0%, #101A2B 100%);
        border-right: 1px solid rgba(120, 155, 202, .16);
        width: 188px !important;
        min-width: 188px !important;
        max-width: 188px !important;
        flex: 0 0 188px !important;
    }
    [data-testid="stSidebar"] > div {
        width: 188px !important;
    }

    .block-container {
        max-width: none;
        padding-top: .45rem;
        padding-left: 20px;
        padding-right: 20px;
        padding-bottom: 1.2rem;
    }

    .brand { padding-bottom: 12px; }
    .brand-icon {
        border-radius: 11px;
        background: linear-gradient(140deg, #8B5CF6, #318BFF);
    }

    .top-context {
        color: #AFC0D6;
        font-size: 12px;
        padding: 7px 0 10px;
    }
    .top-dot {
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #22C55E;
        margin-right: 7px;
        box-shadow: 0 0 10px rgba(34,197,94,.7);
    }
    .top-separator { color: #566A84; padding: 0 8px; }
    .top-status {
        color: #8CE4B1;
        font-size: 10px;
        font-weight: 800;
        text-align: right;
        padding: 7px 0 10px;
        letter-spacing: .04em;
        white-space: nowrap;
    }
    div[data-testid="stTextInput"] input {
        background: rgba(31, 47, 69, .88);
        border: 1px solid rgba(137, 164, 202, .20);
        border-radius: 8px;
        color: #E8F0FC;
        min-height: 35px;
        font-size: 12px;
    }
    div[data-testid="stTextInput"] input:focus {
        border-color: rgba(49, 139, 255, .75);
        box-shadow: 0 0 0 1px rgba(49, 139, 255, .25);
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }

    .hero-panel {
        min-height: 66px;
        box-sizing: border-box;
        padding: 12px 15px;
        margin-bottom: 14px;
        border-radius: 10px;
        background:
            linear-gradient(105deg, rgba(24, 48, 78, .97), rgba(40, 34, 57, .93));
        border: 1px solid rgba(122, 153, 202, .20);
        box-shadow: 0 8px 26px rgba(0,0,0,.14);
    }
    .hero-title { font-size: clamp(19px, 2vw, 22px); line-height: 1.2; }
    .hero-copy { font-size: 10px; margin-top: 4px; }
    .eyebrow { display: none; }

    div[data-testid="stPlotlyChart"] {
        background: linear-gradient(145deg, rgba(30, 45, 66, .96), rgba(25, 37, 56, .96));
        border: 1px solid rgba(145, 170, 207, .15);
        border-radius: 12px;
        padding: 7px 8px 1px;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stPlotlyChart"] {
        background: transparent;
        border: 0;
        border-radius: 0;
        padding: 0;
    }

    /* Pixel-proportioned layout */
    [data-testid="stSidebar"] {
        width: 194px !important; min-width:194px !important;
        max-width:194px !important; flex:0 0 194px !important;
        background:linear-gradient(180deg,#14283B 0%,#12283A 52%,#102235 100%) !important;
        border-right:1px solid rgba(103,153,197,.23) !important;
    }
    [data-testid="stSidebar"] > div { width:194px !important; }
    [data-testid="stSidebar"] > div:first-child { padding: .72rem .68rem .9rem !important; }
    [data-testid="stSidebar"] .brand {
        min-height:64px; padding:4px 4px 13px !important; margin-bottom:9px;
    }
    [data-testid="stSidebar"] .brand-icon {
        width:35px;height:35px;flex:0 0 35px;border-radius:11px;
        background:linear-gradient(140deg,#8B5CF6,#18B9D5);
    }
    [data-testid="stSidebar"] .brand-name {font-size:17px;}
    [data-testid="stSidebar"] .brand-sub {font-size:7px;letter-spacing:.04em;}
    .block-container {
        max-width:none !important;
        padding-top:.25rem !important;padding-left:26px !important;
        padding-right:26px !important;padding-bottom:1rem !important;
    }
    [data-testid="stMain"] > div:first-child {padding-top:0 !important;}
    [data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"]:has(input[placeholder*="Search IP"]) {
        min-height:86px;box-sizing:border-box;
        background:linear-gradient(100deg,rgba(25,43,63,.98),rgba(31,40,60,.98)) !important;
        border:0 !important;border-bottom:1px solid rgba(123,157,196,.20) !important;
        border-radius:0 !important;box-shadow:0 5px 18px rgba(0,0,0,.16) !important;
        margin:-4px -26px 19px !important;padding:10px 26px 8px !important;
    }
    [data-testid="stMain"] input[placeholder*="Search IP"] {
        min-height:34px !important;height:34px !important;
        background:#24364D !important;border:1px solid rgba(153,179,211,.30) !important;
        border-radius:8px !important;font-size:11px !important;
    }
    .toolbar-status {
        min-height:23px !important;height:23px !important;justify-content:flex-start !important;
        display:inline-flex !important;padding:0 9px !important;border-radius:6px !important;
        font-size:9px !important;background:rgba(12,113,81,.22) !important;
        align-items:center;gap:8px;color:#9DECCB;font-weight:800;letter-spacing:.045em;white-space:nowrap;
    }
    .toolbar-status .status-led { width:7px;height:7px;border-radius:50%;background:#31D39A;box-shadow:0 0 10px #31D39A; }
    .toolbar-source {padding-left:3px;color:#B6C7DE;font-weight:600;letter-spacing:0;}
    .toolbar-identity {display:flex;align-items:center;justify-content:flex-end;gap:8px;min-height:45px;color:#EAF2FC;font-size:9px;white-space:nowrap;}
    .toolbar-identity b {display:block;font-size:9px;letter-spacing:.04em;}
    .toolbar-identity small {display:block;color:#8FA6C1;font-size:7px;margin-top:2px;}
    .toolbar-avatar {width:27px;height:27px;display:inline-flex;align-items:center;justify-content:center;border-radius:50%;background:linear-gradient(135deg,#8B5CF6,#20B8D5);color:white;font-weight:800;font-size:11px;box-shadow:0 0 0 3px rgba(99,102,241,.14);}

    .hero-panel {
        min-height:0 !important;padding:0 !important;margin:0 0 17px !important;
        border:0 !important;border-radius:0 !important;box-shadow:none !important;
        background:transparent !important;
    }
    .hero-title {font-size:23px !important;line-height:1.18 !important;}
    .hero-copy {font-size:11px !important;margin-top:5px !important;color:#A9BCD1 !important;}

    div[data-testid="stMain"] div[data-testid="stHorizontalBlock"]:has(div[data-testid="stPlotlyChart"]) {
        align-items:stretch !important;
    }
    div[data-testid="stPlotlyChart"] {min-height:250px;}
    div[data-testid="stPlotlyChart"] iframe {min-height:240px;}

    /* FINAL VISUAL FIXES */
    header[data-testid="stHeader"] { height:0 !important; min-height:0 !important; background:transparent !important; box-shadow:none !important; }
    [data-testid="stAppViewContainer"] > .main { padding-top:0 !important; }
    [data-testid="stMain"] > div:first-child { padding-top:0 !important; }
    .block-container { padding-top:1rem !important; padding-bottom:1.4rem !important; }
    [data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"]:has(input[placeholder*="Search IP"]) {
        position:relative !important; z-index:1 !important; margin:0 0 18px 0 !important;
        padding:12px 16px 10px !important; min-height:88px !important; overflow:visible !important;
        background:linear-gradient(105deg,#172B43 0%,#1D2C43 58%,#28253D 100%) !important;
        border:1px solid rgba(111,161,220,.34) !important; border-top:2px solid rgba(66,153,245,.72) !important;
        border-radius:0 0 13px 13px !important; box-shadow:0 8px 24px rgba(0,0,0,.22),inset 0 1px rgba(255,255,255,.045) !important;
    }
    [data-testid="stMain"] input[placeholder*="Search IP"] { height:38px !important; min-height:38px !important; background:#0D1B2D !important; border:1px solid rgba(132,174,226,.42) !important; color:#F5F8FF !important; }
    [data-testid="stMain"] input[placeholder*="Search IP"]::placeholder { color:#A5B6CC !important; opacity:1 !important; }

    /* ===== Updated Sidebar with Distinct Multi-Color Boxes ===== */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #112236 0%, #0D1B2C 100%) !important;
        border-right: 1px solid rgba(111, 155, 211, 0.16) !important;
    }

    [data-testid="stSidebar"] .brand {
        border-bottom: none !important;
        padding-bottom: 8px !important;
        margin-bottom: 6px !important;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 9px !important;
        padding: 4px 0 14px !important;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] > label,
    [data-testid="stSidebar"] div[role="radiogroup"] label[data-baseweb="radio"] {
        min-height: 40px !important;
        padding: 9px 12px !important;
        border-radius: 10px !important;
        color: #FFFFFF !important;
        font-size: 11.5px !important;
        font-weight: 700 !important;
        border: 1px solid rgba(255, 255, 255, 0.18) !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.24) !important;
        transition: transform 0.16s ease, filter 0.16s ease, box-shadow 0.16s ease !important;
    }

    /* 1. Dashboard Overview — Royal Blue */
    [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(1),
    [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(1):has(input:checked) {
        background: linear-gradient(95deg, #2563EB 0%, #38BDF8 100%) !important;
    }

    /* 2. Attack Intelligence — Violet / Purple */
    [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(2),
    [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(2):has(input:checked) {
        background: linear-gradient(95deg, #7C3AED 0%, #A855F7 100%) !important;
    }

    /* 3. Traffic Analytics — Teal / Cyan */
    [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(3),
    [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(3):has(input:checked) {
        background: linear-gradient(95deg, #0D9488 0%, #2DD4BF 100%) !important;
    }

    /* 4. Data Explorer — Amber / Gold */
    [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(4),
    [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(4):has(input:checked) {
        background: linear-gradient(95deg, #D97706 0%, #FBBF24 100%) !important;
    }

    /* 5. Data Quality — Emerald Green */
    [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(5),
    [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(5):has(input:checked) {
        background: linear-gradient(95deg, #059669 0%, #34D399 100%) !important;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        filter: brightness(1.12) !important;
        transform: translateX(3px) !important;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        border: 1.5px solid #FFFFFF !important;
        box-shadow: 0 0 16px rgba(255, 255, 255, 0.25), 0 6px 16px rgba(0, 0, 0, 0.35) !important;
        transform: translateX(2px) !important;
    }

    .sidebar-meta-title {
        color: #7E96B5;
        font-size: 9.5px;
        font-weight: 800;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin: 10px 0 8px 2px;
    }

    .sidebar-meta-item {
        color: #38BDF8;
        font-size: 11px;
        font-weight: 600;
        margin: 0 0 7px 2px;
        line-height: 1.3;
    }

    [data-testid="stSidebar"] .status-card {
        margin-top: 12px;
        border-radius: 10px !important;
        padding: 11px 12px !important;
        background: linear-gradient(135deg, rgba(16, 118, 86, 0.35), rgba(13, 84, 66, 0.45)) !important;
        border: 1px solid rgba(45, 212, 150, 0.38) !important;
        color: #34D399 !important;
        font-size: 10.5px !important;
        font-weight: 800 !important;
        letter-spacing: 0.03em;
    }

    [data-testid="stSidebar"] .status-card .small-muted {
        display: block;
        color: #A7F3D0 !important;
        font-weight: 500 !important;
        font-size: 10px !important;
        margin-top: 3px;
    }

    [data-testid="stSidebar"] .stButton > button {
        width: 100% !important;
        background: linear-gradient(95deg, #2575FC 0%, #318BFF 100%) !important;
        border: 1px solid rgba(115, 179, 255, 0.4) !important;
        border-radius: 9px !important;
        color: #FFFFFF !important;
        font-size: 11.5px !important;
        font-weight: 700 !important;
        padding: 8px 12px !important;
        box-shadow: 0 4px 14px rgba(37, 117, 252, 0.3) !important;
    }

    [data-testid="stSidebar"] .stButton > button:hover {
        filter: brightness(1.12) !important;
        border-color: #FFFFFF !important;
    }

    /* Overview summary table */
    .nids-summary-wrap { width:100%; overflow-x:auto; border-radius:12px; border:1px solid var(--nids-table-border); background:var(--nids-table-bg); box-shadow:0 9px 24px rgba(0,0,0,.20); padding:8px 12px 10px; box-sizing:border-box; }
    table.nids-summary { width:100%; border-collapse:separate; border-spacing:0; color:#EAF2FC; font-family:Inter,Arial,sans-serif; font-size:11px; background:transparent !important; }
    table.nids-summary thead th { text-align:left; padding:10px 9px; color:#BBD0EA; font-size:9px; text-transform:uppercase; letter-spacing:.075em; background:linear-gradient(90deg,#263D5A,#2B3856) !important; border-bottom:1px solid rgba(125,169,222,.28); }
    table.nids-summary thead th:nth-child(2),table.nids-summary thead th:nth-child(4) { text-align:right; }
    table.nids-summary tbody tr { background:rgba(30,48,72,.66) !important; }
    table.nids-summary tbody tr:nth-child(even) { background:rgba(40,58,83,.58) !important; }
    table.nids-summary tbody tr:hover { background:rgba(49,139,255,.17) !important; }
    table.nids-summary tbody td { padding:8px 9px; border-bottom:1px solid rgba(133,164,204,.12); background:transparent !important; color:#E7EFFB; }
    table.nids-summary tbody tr:last-child td { border-bottom:0; }
    table.nids-summary td.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
    .summary-class { display:flex; align-items:center; gap:8px; font-weight:750; white-space:nowrap; }
    .summary-dot { width:8px; height:8px; flex:0 0 8px; border-radius:50%; box-shadow:0 0 9px currentColor; }
    .summary-track { width:100%; height:8px; border-radius:99px; background:rgba(105,130,163,.24); overflow:hidden; }
    .summary-fill { height:100%; min-width:2px; border-radius:99px; box-shadow:0 0 8px rgba(255,255,255,.12); }
    .summary-share { display:inline-block; min-width:65px; text-align:center; padding:3px 7px; border-radius:20px; font-size:10px; font-weight:800; background:rgba(110,160,225,.14); border:1px solid rgba(130,170,220,.17); }
    @media(max-width:700px) { .block-container{padding-left:12px !important;padding-right:12px !important;} .nids-summary-wrap{padding:5px;} table.nids-summary{font-size:10px;} }

    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. DATABASE FUNCTIONS
# ============================================================

def open_connection():
    """Open a short-lived SQLite connection for a query."""

    if DB_PATH.exists():
        database_path = DB_PATH
    else:
        database_path = hf_hub_download(
            repo_id="elishbakanwal697/network-intrusion-detection-data",
            filename="network_intrusion.db",
            repo_type="dataset"
        )

    return sqlite3.connect(str(database_path), timeout=30)

@st.cache_data(ttl=300, show_spinner=False)
def query_db(sql, params=()):
    """Run a read-only dashboard query and cache its result."""
    connection = open_connection()
    try:
        return pd.read_sql_query(sql, connection, params=params)
    finally:
        connection.close()


@st.cache_data(ttl=3600, show_spinner=False)
def get_columns():
    result = query_db(f"PRAGMA table_info({TABLE})")
    return result["name"].tolist()


@st.cache_data(ttl=3600, show_spinner=False)
def get_labels():
    result = query_db(
        f"""
        SELECT DISTINCT Label
        FROM {TABLE}
        WHERE Label IS NOT NULL
        ORDER BY Label
        """
    )
    return result["Label"].tolist()


@st.cache_data(ttl=3600, show_spinner=False)
def get_overview():
    return query_db(
        f"""
        SELECT
            COUNT(*) AS total,
            COUNT(DISTINCT Label) AS classes,
            SUM(CASE WHEN Label = 'Benign' THEN 1 ELSE 0 END) AS benign,
            SUM(CASE WHEN Label != 'Benign' THEN 1 ELSE 0 END) AS attacks
        FROM {TABLE}
        """
    )


@st.cache_data(ttl=3600, show_spinner=False)
def get_distribution():
    return query_db(
        f"""
        SELECT Label, COUNT(*) AS records
        FROM {TABLE}
        GROUP BY Label
        ORDER BY records DESC
        """
    )


@st.cache_data(ttl=3600, show_spinner=False)
def get_integrity():
    connection = open_connection()
    try:
        return connection.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        connection.close()


# ============================================================
# 5. COMMON HELPERS
# ============================================================

def style_figure(fig, height=360):
    fig.update_layout(**PLOT_LAYOUT)
    fig.update_layout(height=height)
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(145,164,189,.10)",
        zerolinecolor="rgba(145,164,189,.12)",
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(145,164,189,.10)",
        zerolinecolor="rgba(145,164,189,.12)",
    )
    return fig


def section_heading(title, subtitle=None):
    st.markdown(f"### {title}")
    if subtitle:
        st.caption(subtitle)


def render_header(title, description, eyebrow="NETWORK SECURITY ANALYTICS"):
    st.markdown(
        f"""
        <div class="hero-panel">
            <div class="eyebrow">{eyebrow}</div>
            <div class="hero-title">{title}</div>
            <p class="hero-copy">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(cards):
    """Render distinct colorful KPI cards matching the Overview card style."""
    cols = max(1, min(len(cards), 5))
    cards_html = "".join(
        f'<article class="nids-kpi {color}">'
        f'<div class="nids-kpi-head"><span>{html.escape(str(label))}</span>'
        f'<span class="nids-kpi-icon">{html.escape(str(symbol))}</span></div>'
        f'<div class="nids-kpi-value">{html.escape(str(value))}</div>'
        f'<div class="nids-kpi-detail">{html.escape(str(detail))}</div></article>'
        for label, value, detail, color, symbol in cards
    )
    markup = (
        "<style>"
        f".nids-kpi-grid{{display:grid;grid-template-columns:repeat({cols},minmax(0,1fr));gap:11px;width:100%;margin:0 0 14px;font-family:Inter,Arial,sans-serif;}}"
        ".nids-kpi{box-sizing:border-box;min-width:0;height:82px;min-height:82px;padding:10px 12px;border-radius:10px;border:1px solid rgba(255,255,255,.16);color:#fff;overflow:hidden;box-shadow:0 7px 18px rgba(0,0,0,.22);}"
        ".nids-kpi.blue{background:linear-gradient(130deg,#287FE9,#2454C5);}"
        ".nids-kpi.green{background:linear-gradient(130deg,#17A86D,#07834F);}"
        ".nids-kpi.red{background:linear-gradient(130deg,#F05262,#C92845);}"
        ".nids-kpi.purple{background:linear-gradient(130deg,#9B4CE0,#7133B9);}"
        ".nids-kpi.orange{background:linear-gradient(130deg,#F59E0B,#D65B08);}"
        ".nids-kpi.teal{background:linear-gradient(130deg,#14B8A6,#0E7490);}"
        ".nids-kpi-head{display:flex;justify-content:space-between;align-items:center;gap:5px;color:rgba(255,255,255,.9);font-size:8.5px;font-weight:800;letter-spacing:.06em;}"
        ".nids-kpi-icon{font-size:17px;opacity:.92;}"
        ".nids-kpi-value{color:#fff;font-size:clamp(17px,1.7vw,22px);font-weight:850;line-height:1.25;margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}"
        ".nids-kpi-detail{color:rgba(255,255,255,.84);font-size:8.5px;margin-top:2px;}"
        "@media(max-width:1050px){.nids-kpi-grid{grid-template-columns:repeat(3,minmax(0,1fr));}}"
        "@media(max-width:650px){.nids-kpi-grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;}.nids-kpi{min-height:94px;padding:10px;}}"
        "</style>"
        f'<section class="nids-kpi-grid" aria-label="Key performance indicators">{cards_html}</section>'
    )
    st.html(markup)


def render_kpis(total, benign, attacks, classes):
    attack_pct = (attacks / total * 100) if total else 0
    benign_pct = (benign / total * 100) if total else 0

    cards = [
        ("TOTAL FLOWS", f"{total:,}", "Dataset records", "blue", "↗"),
        ("BENIGN TRAFFIC", f"{benign:,}", f"{benign_pct:.2f}% of records", "green", "⌁"),
        ("ATTACK TRAFFIC", f"{attacks:,}", f"{attack_pct:.2f}% of records", "red", "⚠"),
        ("TRAFFIC CLASSES", f"{classes}", "Benign + attack labels", "purple", "✦"),
        ("ATTACK SHARE", f"{attack_pct:.1f}%", "Of all recorded flows", "orange", "◌"),
    ]
    render_kpi_row(cards)


def render_styled_table(df):
    """Render a DataFrame using the Overview table's dark slate-indigo surface and styling."""
    if df is None or df.empty:
        st.dataframe(df, use_container_width=True, hide_index=True)
        return

    accents = ["#38BDF8", "#F472B6", "#34D399", "#FBBF24", "#A78BFA", "#FB7185"]
    headers = "".join(
        f"<th>{html.escape(str(col))}</th>" for col in df.columns
    )
    rows_html = []
    for idx, (_, row) in enumerate(df.iterrows()):
        accent = accents[idx % len(accents)]
        cells = []
        for col_idx, col in enumerate(df.columns):
            val = row[col]
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                formatted = f"{val:,}" if isinstance(val, int) else f"{val:,.4f}".rstrip("0").rstrip(".")
                cells.append(f'<td class="num">{html.escape(formatted)}</td>')
            elif col_idx == 0:
                cells.append(
                    f'<td><span class="summary-class">'
                    f'<span class="summary-dot" style="color:{accent};background:{accent}"></span>'
                    f'{html.escape(str(val))}</span></td>'
                )
            else:
                cells.append(f"<td>{html.escape(str(val))}</td>")
        rows_html.append(f"<tr>{''.join(cells)}</tr>")

    table_html = (
        '<div class="nids-summary-wrap">'
        '<table class="nids-summary">'
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


# ============================================================
# 6. LOAD DATABASE METADATA
# ============================================================

try:
    columns = get_columns()
    labels = get_labels()
    overview = get_overview()
    distribution = get_distribution()
except Exception as error:
    st.error(f"Unable to read the NIDS database: {error}")
    st.info(f"Expected database location: {DB_PATH}")
    st.stop()

if "Label" not in columns:
    st.error("The SQLite table does not contain a Label column.")
    st.stop()

total = int(overview.iloc[0]["total"] or 0)
classes = int(overview.iloc[0]["classes"] or 0)
benign = int(overview.iloc[0]["benign"] or 0)
attacks = int(overview.iloc[0]["attacks"] or 0)

features = [feature for feature in FEATURES if feature in columns]


# ============================================================
# 7. SIDEBAR + HORIZONTAL NAVIGATION
# ============================================================

PAGE_NAMES = [
    "Overview",
    "Attack Intelligence",
    "Feature Analytics",
    "Data Explorer",
    "Data Quality",
]

st.session_state.setdefault("sidebar_page", "Overview")
st.session_state.setdefault("top_page", "Overview")


def sync_from_sidebar():
    st.session_state.top_page = st.session_state.sidebar_page


def sync_from_top():
    st.session_state.sidebar_page = st.session_state.top_page


with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">🛡</div>
            <div>
                <div class="brand-name">NIDS</div>
                <div class="brand-sub">NETWORK SECURITY ANALYTICS</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.radio(
        "Sidebar navigation",
        PAGE_NAMES,
        key="sidebar_page",
        on_change=sync_from_sidebar,
        label_visibility="collapsed",
        format_func=lambda item: {
            "Overview": "▦  Dashboard Overview",
            "Attack Intelligence": "⚔  Attack Intelligence",
            "Feature Analytics": "📊  Traffic Analytics",
            "Data Explorer": "🔍  Data Explorer",
            "Data Quality": "✓  Data Quality",
        }[item],
    )

    st.markdown(
        f"""
        <div class="sidebar-meta-title">DATA SOURCE</div>
        <div class="sidebar-meta-item">CIC-IDS2017</div>
        <div class="sidebar-meta-item">SQLite · network_traffic</div>
        <div class="sidebar-meta-item">{classes} traffic classes</div>
        <div class="status-card">
            ● &nbsp;DATABASE CONNECTED
            <span class="small-muted">Historical network-flow dataset</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    if st.button("↻  Refresh dashboard", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

with st.container(border=True):
    toolbar_search, toolbar_space, toolbar_identity = st.columns(
        [3.6, 1.8, 1.15], vertical_alignment="center"
    )
    with toolbar_search:
        global_search = st.text_input(
            "Global record search",
            placeholder="⌕   Search IP, attack label, protocol or flow value...",
            label_visibility="collapsed",
            key="global_record_search",
        )
        st.markdown(
            '<div class="toolbar-status"><span class="status-led"></span>'
            '<span>DATABASE ONLINE</span><span class="toolbar-source">· Dataset: CIC-IDS2017</span></div>',
            unsafe_allow_html=True,
        )
    with toolbar_identity:
        st.markdown(
            '<div class="toolbar-identity"><span class="toolbar-avatar">A</span>'
            '<span><b>ANALYST</b><small>LOCAL WORKSPACE</small></span></div>',
            unsafe_allow_html=True,
        )

page = st.session_state.sidebar_page


# ============================================================
# 8. OVERVIEW PAGE
# ============================================================

if page == "Overview":
    render_header(
        "Network Intrusion Detection System",
        "Explore network traffic, examine attack patterns and understand the CIC-IDS2017 dataset.",
    )

    render_kpis(total, benign, attacks, classes)

    st.write("")
    left, right = st.columns([1.02, 1.98], gap="small")

    with left:
        with st.container(border=True):
            section_heading("Traffic Composition", "Benign and attack-labelled flows")
            composition = pd.DataFrame({
                "Traffic": ["Benign", "Attack"],
                "Records": [benign, attacks],
            })

            fig = px.pie(
                composition,
                names="Traffic",
                values="Records",
                hole=0.68,
                color="Traffic",
                color_discrete_map={
                    "Benign": COLORS["green"],
                    "Attack": COLORS["red"],
                },
            )
            fig.update_traces(
                textinfo="percent",
                textfont_size=13,
                marker={"line": {"color": "#0D1728", "width": 3}},
                hovertemplate="%{label}<br>%{value:,} flows<br>%{percent}<extra></extra>",
            )
            fig.add_annotation(
                text=f"<b>{total:,}</b><br><span style='font-size:11px'>TOTAL FLOWS</span>",
                x=0.5, y=0.5, showarrow=False,
                font={"size": 19, "color": "#F2F6FC"},
            )
            style_figure(fig, 235)
            fig.update_layout(showlegend=True, legend={"orientation": "h", "y": -0.04})
            st.plotly_chart(fig, use_container_width=True)

    with right:
        with st.container(border=True):
            chart_title, chart_filter = st.columns([1.8, 1], vertical_alignment="center")
            with chart_title:
                section_heading("Traffic Class Distribution")
            with chart_filter:
                top_n = st.selectbox(
                    "Display traffic classes",
                    [5, 8, 10, 12, 15],
                    index=2,
                    label_visibility="collapsed",
                    key="overview_top_n",
                )
            top_data = distribution.head(min(top_n, len(distribution))).sort_values("records", ascending=True)

            fig = px.bar(
                top_data,
                x="records",
                y="Label",
                orientation="h",
                color="Label",
                color_discrete_sequence=[
                    COLORS["blue"], COLORS["red"], COLORS["orange"],
                    COLORS["purple"], COLORS["cyan"], COLORS["green"],
                ],
                labels={"records": "Number of flows", "Label": "Traffic class"},
            )
            fig.update_layout(showlegend=False, yaxis_title="")
            fig.update_traces(
                marker_line_width=0,
                hovertemplate="%{y}<br>%{x:,} flows<extra></extra>",
            )
            style_figure(fig, 235)
            st.plotly_chart(fig, use_container_width=True)

    st.write("")
    with st.container(border=True):
        section_heading("Dataset Class Summary", "Exact counts from the SQLite network_traffic table")
        summary = distribution.copy()
        summary["Share (%)"] = (summary["records"] / total * 100).round(3) if total else 0
        summary = summary.rename(columns={"Label": "Traffic Class", "records": "Records"})
        summary["Relative Volume"] = summary["Records"]
        class_palette = {
            "Benign": "#8B7CFF", "Bot": "#F472B6", "DDoS": "#FB7185",
            "DoS Hulk": "#FBBF24", "DoS GoldenEye": "#F59E0B",
            "DoS Slowhttptest": "#FDBA74", "DoS slowloris": "#F97316",
            "FTP-Patator": "#38BDF8", "SSH-Patator": "#22D3EE",
            "PortScan": "#34D399", "Heartbleed": "#E879F9",
            "Infiltration": "#A78BFA", "Web Attack – Brute Force": "#F87171",
            "Web Attack – Sql Injection": "#FB923C", "Web Attack – XSS": "#C084FC",
        }
        max_records = max(int(summary["Records"].max()), 1)
        table_rows = []
        for _, row in summary.iterrows():
            label = str(row["Traffic Class"])
            safe_label = html.escape(label)
            accent = class_palette.get(label, "#60A5FA")
            records = int(row["Records"])
            share = float(row["Share (%)"])
            width = max(1.0, records / max_records * 100)
            table_rows.append(
                '<tr>'
                f'<td><span class="summary-class"><span class="summary-dot" style="color:{accent};background:{accent}"></span>{safe_label}</span></td>'
                f'<td class="num">{records:,}</td>'
                f'<td><div class="summary-track"><div class="summary-fill" style="width:{width:.3f}%;background:linear-gradient(90deg,{accent},{accent}99)"></div></div></td>'
                f'<td class="num"><span class="summary-share" style="color:{accent}">{share:.3f}%</span></td>'
                '</tr>'
            )
        summary_html = (
            '<div class="nids-summary-wrap"><table class="nids-summary">'
            '<thead><tr><th>Traffic Class</th><th>Records</th><th>Relative Volume</th><th>Share (%)</th></tr></thead>'
            '<tbody>' + ''.join(table_rows) + '</tbody></table></div>'
        )
        st.markdown(summary_html, unsafe_allow_html=True)
        st.caption("Class imbalance matters: evaluate models using per-class precision, recall and F1-score.")


# ============================================================
# 9. ATTACK INTELLIGENCE PAGE
# ============================================================

elif page == "Attack Intelligence":
    render_header(
        "Attack Intelligence",
        "Compare attack categories and investigate how malicious traffic is represented in the dataset.",
        "THREAT LANDSCAPE",
    )

    attack_data = distribution[distribution["Label"] != "Benign"].copy()
    attack_total = int(attack_data["records"].sum())
    largest_category = str(attack_data.iloc[0]["Label"]) if not attack_data.empty else "N/A"
    attack_share = (attack_total / total * 100) if total else 0

    render_kpi_row([
        ("ATTACK RECORDS", f"{attack_total:,}", "Malicious network flows", "red", "⚠"),
        ("ATTACK CATEGORIES", f"{len(attack_data):,}", "Distinct attack labels", "purple", "✦"),
        ("LARGEST CATEGORY", largest_category, "Top attack volume", "orange", "↗"),
        ("ATTACK SHARE", f"{attack_share:.2f}%", "Share of total flows", "blue", "◌"),
    ])

    st.write("")
    left, right = st.columns([1.2, 1], gap="large")

    with left:
        section_heading("Attack category comparison", "Select the attack types you want to compare.")
        selected_attacks = st.multiselect(
            "Attack categories",
            attack_data["Label"].tolist(),
            default=attack_data["Label"].tolist(),
        )

        if selected_attacks:
            placeholders = ",".join(["?"] * len(selected_attacks))
            filtered = query_db(
                f"""
                SELECT Label, COUNT(*) AS records
                FROM {TABLE}
                WHERE Label IN ({placeholders})
                GROUP BY Label
                ORDER BY records DESC
                """,
                tuple(selected_attacks),
            )

            bar_data = filtered.sort_values("records", ascending=True)
            fig = px.bar(
                bar_data,
                x="records",
                y="Label",
                orientation="h",
                color="records",
                color_continuous_scale=["#263B5A", "#318BFF", "#F05252"],
                labels={"records": "Number of flows", "Label": "Attack category"},
            )
            fig.update_layout(coloraxis_showscale=False, yaxis_title="")
            fig.update_traces(hovertemplate="%{y}<br>%{x:,} flows<extra></extra>")
            style_figure(fig, 410)
            st.plotly_chart(fig, use_container_width=True)

            render_styled_table(
                filtered.rename(columns={"Label": "Attack category", "records": "Records"})
            )
        else:
            st.warning("Select at least one attack category.")

    with right:
        section_heading("Share of attack records", "Distribution within attack-labelled traffic only.")
        if not attack_data.empty:
            fig = px.pie(
                attack_data,
                names="Label",
                values="records",
                hole=0.58,
                color_discrete_sequence=[
                    "#318BFF", "#F05252", "#F59E0B", "#A78BFA",
                    "#22C55E", "#22D3EE", "#E879F9", "#64748B",
                ],
            )
            fig.update_traces(
                textinfo="percent",
                marker={"line": {"color": "#0D1728", "width": 2}},
                hovertemplate="%{label}<br>%{value:,} flows<br>%{percent}<extra></extra>",
            )
            fig.update_layout(showlegend=True, legend={"font": {"size": 10}})
            style_figure(fig, 410)
            st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "These are dataset class frequencies, not live alerts or counts of attacks blocked by a security system."
    )


# ============================================================
# 10. FEATURE ANALYTICS PAGE
# ============================================================

elif page == "Feature Analytics":
    render_header(
        "Network Traffic Analytics",
        "Explore numerical network-flow features and compare their distributions across traffic labels.",
        "FEATURE EXPLORATION",
    )

    if not features:
        st.warning("No configured numerical features were found in the database.")
        st.stop()

    first, second = st.columns(2)
    with first:
        selected_feature = st.selectbox("Select network feature", features)
    with second:
        selected_label = st.selectbox("Select traffic category", ["All Traffic"] + labels)

    if selected_label == "All Traffic":
        count_result = query_db(
            f"""
            SELECT COUNT(*) AS n FROM {TABLE}
            WHERE "{selected_feature}" IS NOT NULL
              AND typeof("{selected_feature}") IN ('integer', 'real')
            """
        )
    else:
        count_result = query_db(
            f"""
            SELECT COUNT(*) AS n FROM {TABLE}
            WHERE Label = ?
              AND "{selected_feature}" IS NOT NULL
              AND typeof("{selected_feature}") IN ('integer', 'real')
            """,
            (selected_label,),
        )

    matching_count = int(count_result.iloc[0]["n"])
    stride = max(1, matching_count // CHART_LIMIT)

    if matching_count > CHART_LIMIT:
        if selected_label == "All Traffic":
            sample = query_db(
                f"""
                SELECT "{selected_feature}" AS feature_value, Label
                FROM {TABLE}
                WHERE "{selected_feature}" IS NOT NULL
                  AND typeof("{selected_feature}") IN ('integer', 'real')
                  AND rowid % ? = 0
                LIMIT ?
                """,
                (stride, CHART_LIMIT),
            )
        else:
            sample = query_db(
                f"""
                SELECT "{selected_feature}" AS feature_value, Label
                FROM {TABLE}
                WHERE Label = ?
                  AND "{selected_feature}" IS NOT NULL
                  AND typeof("{selected_feature}") IN ('integer', 'real')
                  AND rowid % ? = 0
                LIMIT ?
                """,
                (selected_label, stride, CHART_LIMIT),
            )
    else:
        if selected_label == "All Traffic":
            sample = query_db(
                f"""
                SELECT "{selected_feature}" AS feature_value, Label
                FROM {TABLE}
                WHERE "{selected_feature}" IS NOT NULL
                  AND typeof("{selected_feature}") IN ('integer', 'real')
                """
            )
        else:
            sample = query_db(
                f"""
                SELECT "{selected_feature}" AS feature_value, Label
                FROM {TABLE}
                WHERE Label = ?
                  AND "{selected_feature}" IS NOT NULL
                  AND typeof("{selected_feature}") IN ('integer', 'real')
                """,
                (selected_label,),
            )

    sample["feature_value"] = pd.to_numeric(sample["feature_value"], errors="coerce")
    sample = sample.dropna(subset=["feature_value"])

    st.caption(
        f"{len(sample):,} records displayed from {matching_count:,} matching database records. "
        "Large selections use a systematic row-ID sample for exploration."
    )

    if not sample.empty:
        values = sample["feature_value"]
        render_kpi_row([
            ("SAMPLED RECORDS", f"{len(sample):,}", "Displayed flow rows", "blue", "↗"),
            ("MEAN", f"{values.mean():,.3g}", "Arithmetic average", "green", "⌁"),
            ("MEDIAN", f"{values.median():,.3g}", "50th percentile", "purple", "✦"),
            ("STANDARD DEVIATION", f"{values.std():,.3g}", "Spread of values", "orange", "◌"),
        ])

        st.write("")
        chart_type = st.radio(
            "Visualization",
            ["Histogram", "Box plot", "Violin plot"],
            horizontal=True,
        )

        if chart_type == "Histogram":
            fig = px.histogram(
                sample,
                x="feature_value",
                color="Label",
                nbins=55,
                marginal="box",
                labels={"feature_value": selected_feature},
                color_discrete_sequence=[
                    COLORS["blue"], COLORS["red"], COLORS["orange"],
                    COLORS["green"], COLORS["purple"], COLORS["cyan"],
                ],
            )
        elif chart_type == "Box plot":
            fig = px.box(
                sample,
                x="Label",
                y="feature_value",
                color="Label",
                labels={"feature_value": selected_feature},
            )
        else:
            fig = px.violin(
                sample,
                x="Label",
                y="feature_value",
                color="Label",
                box=True,
                points=False,
                labels={"feature_value": selected_feature},
            )

        fig.update_layout(title=f"{chart_type}: {selected_feature}")
        style_figure(fig, 440)
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("View descriptive statistics"):
            stats_df = values.describe().to_frame("Value").round(4).reset_index()
            stats_df = stats_df.rename(columns={"index": "Statistic"})
            render_styled_table(stats_df)
    else:
        st.warning("No numeric records were found for this feature and category.")


# ============================================================
# 11. DATA EXPLORER PAGE
# ============================================================

elif page == "Data Explorer":
    render_header(
        "Network Traffic Data Explorer",
        "Filter, inspect and export selected records from the SQLite dataset.",
        "RECORD INVESTIGATION",
    )

    first, second = st.columns([1.3, 1])
    with first:
        selected_label = st.selectbox("Filter by traffic label", ["All Traffic"] + labels)
    with second:
        page_size = st.selectbox("Records per page", [10, 25, 50, 100], index=1)

    if selected_label == "All Traffic":
        total_result = query_db(f"SELECT COUNT(*) AS total FROM {TABLE}")
        total_records = int(total_result.iloc[0]["total"])
    else:
        total_result = query_db(
            f"SELECT COUNT(*) AS total FROM {TABLE} WHERE Label = ?",
            (selected_label,),
        )
        total_records = int(total_result.iloc[0]["total"])

    total_pages = max(1, (total_records + page_size - 1) // page_size)
    page_number = st.number_input(
        "Page number",
        min_value=1,
        max_value=total_pages,
        value=1,
        step=1,
    )
    offset = (page_number - 1) * page_size

    if selected_label == "All Traffic":
        records = query_db(
            f"SELECT * FROM {TABLE} LIMIT ? OFFSET ?",
            (page_size, offset),
        )
    else:
        records = query_db(
            f"SELECT * FROM {TABLE} WHERE Label = ? LIMIT ? OFFSET ?",
            (selected_label, page_size, offset),
        )

    st.caption(f"Page {page_number:,} of {total_pages:,} · {total_records:,} matching records")

    search_text = global_search or st.text_input(
        "Search within the displayed page",
        placeholder="Search a value or keyword in these displayed records...",
        key="local_page_search",
    )

    if search_text:
        mask = records.astype(str).apply(
            lambda column: column.str.contains(search_text, case=False, regex=False)
        ).any(axis=1)
        records = records[mask]

    render_kpi_row([
        ("MATCHING RECORDS", f"{total_records:,}", "Total filtered rows", "blue", "↗"),
        ("DISPLAYED ROWS", f"{len(records):,}", "Current page view", "teal", "⌁"),
        ("CURRENT PAGE", f"{page_number:,} / {total_pages:,}", f"{page_size} per page", "purple", "✦"),
        ("ACTIVE FILTER", selected_label, "Traffic class scope", "orange", "◌"),
    ])

    render_styled_table(records)

    csv_data = records.to_csv(index=False).encode("utf-8")
    st.download_button(
        "↓  Export displayed records as CSV",
        data=csv_data,
        file_name="nids_displayed_records.csv",
        mime="text/csv",
    )

    st.caption(
        "Search applies to the currently displayed page. Use the label filter and page number "
        "to navigate the larger database."
    )


# ============================================================
# 12. DATA QUALITY PAGE
# ============================================================

elif page == "Data Quality":
    render_header(
        "Data Quality & ETL Validation",
        "Review database-level checks and the cleaning decisions documented during Project 1.",
        "PIPELINE HEALTH",
    )

    quality_summary = query_db(
        f"""
        SELECT
            COUNT(*) AS total,
            COUNT(DISTINCT Label) AS classes,
            SUM(CASE WHEN Label IS NULL THEN 1 ELSE 0 END) AS missing_labels
        FROM {TABLE}
        """
    )

    db_total = int(quality_summary.iloc[0]["total"])
    db_classes = int(quality_summary.iloc[0]["classes"])
    missing_labels = int(quality_summary.iloc[0]["missing_labels"])

    render_kpi_row([
        ("DATABASE RECORDS", f"{db_total:,}", "Total SQLite flows", "blue", "↗"),
        ("TRAFFIC CLASSES", f"{db_classes}", "Labelled categories", "purple", "✦"),
        ("MISSING LABELS", f"{missing_labels:,}", "Null label count", "green", "✓"),
    ])

    st.write("")
    section_heading("Database validation", "The integrity check can take a little time on a large SQLite file.")

    with st.spinner("Checking SQLite database integrity..."):
        try:
            integrity = get_integrity()
            integrity_error = None
        except Exception as error:
            integrity = "not checked"
            integrity_error = str(error)

    validation = pd.DataFrame({
        "Validation": [
            "Database file exists",
            "Expected record count",
            "Expected traffic class count",
            "No missing labels",
            "SQLite integrity check",
        ],
        "Result": [
            "PASS" if DB_PATH.exists() else "FAIL",
            "PASS" if db_total == 2_313_244 else "CHECK",
            "PASS" if db_classes == 15 else "CHECK",
            "PASS" if missing_labels == 0 else "CHECK",
            "PASS" if integrity == "ok" else "CHECK",
        ],
    })

    render_styled_table(validation)

    if integrity_error:
        st.warning(f"SQLite integrity check could not complete: {integrity_error}")
    else:
        st.caption(f"SQLite integrity result: {integrity}")

    st.write("")
    section_heading("Documented ETL cleaning decisions", "Recorded outcomes from the completed Project 1 pipeline.")

    with st.expander("Duplicate conflict handling", expanded=True):
        st.markdown(
            """
            - 270 feature combinations had conflicting labels.
            - 566 ambiguous records were excluded.
            - Original Parquet source files were preserved.
            """
        )

    with st.expander("Negative value treatment"):
        st.markdown(
            """
            - 3,328 negative feature values were changed to missing values
              across ten targeted features.
            - Rows were retained.
            - The original cleaned data was preserved separately.
            """
        )

    with st.expander("TCP window features"):
        st.markdown(
            """
            - Special `-1` values in `Init Fwd Win Bytes` and
              `Init Bwd Win Bytes` were intentionally preserved for investigation.
            """
        )

    st.info(
        "The live checks above describe the SQLite database. The documented cleaning "
        "decisions describe the earlier ETL workflow; they are not recalculated on every dashboard visit."
    )


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()
st.markdown(
    """
    <div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;">
        <span class="small-muted">NIDS · CIC-IDS2017 · ETL & Exploratory Data Analysis</span>
        <span class="small-muted">Historical dataset analytics · Not a live monitoring system</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# python -m streamlit run app.py
