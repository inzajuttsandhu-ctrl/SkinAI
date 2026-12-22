"""
SkinAI – Streamlit web app (v5.0, dashboard design)
Run:  streamlit run app.py
Needs skinai_model.keras and class_names.json in the same folder,
plus ai_engine.py, chatbot.py and records.py (the AI modules).
Educational prototype only – NOT a medical diagnostic tool.

Pages
  Analyze          – image + symptoms -> TTA prediction, uncertainty, Grad-CAM,
                     K-Means affected area, skin check, AI guide, PDF, feedback
  Assistant        – offline NLP chatbot (TF-IDF + cosine similarity)
  Patient Records  – saved scans, history and comparison
  Model Insights   – metrics, dataset, training plots, AI techniques
"""
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

import ai_engine as ae
import chatbot
import knowledge as kb
import optimizer
import records

APP_DIR = Path(__file__).resolve().parent
LOW_CONFIDENCE = 0.60          # below this the result is marked "Uncertain"
VERSION = "v5.0"

# Results on the held-out test set (from the training notebook)
TEST_METRICS = {
    "accuracy": 0.6787,
    "per_class": {
        "Acne":      (0.635, 0.856, 0.729),
        "Eczema":    (0.645, 0.763, 0.700),
        "Psoriasis": (0.761, 0.530, 0.625),
    },
}
DATASET_COUNTS = {"Acne": 882, "Eczema": 1235, "Psoriasis": 1757}

st.set_page_config(
    page_title="SkinAI — AI Dermatology Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="auto",   # open on computers, closed on phones
)

# =====================================================================
# Themes — every colour in the app comes from the selected theme
# =====================================================================
THEMES = {
    "Forest Espresso": dict(   # original: dark beige boxes + deep forest green
        bg="#160E0A", card="#2A2019", raised="#3A2D22", sunk="#211812", border="#4A3A2D", border_soft="#3A2D23",
        hover="#43352A", glass1="#34281F", glass2="#211913", text="#F2ECE6", muted="#B3A69B", faint="#7F7268",
        a="#5FC487", a_strong="#2E7A4A", a_deep="#1F4E2E", a_deep2="#163A23", a_mid="#4E8B63",
        a_light="#9FE0B6", a_lighter="#DDF3E4", a_text="#B8DEC4",
        g="#D49B54", g_light="#E8C08A", g_dark="#9C6A2F", g_text="#F2E6D6", g_soft="#3A2918", on_g="#1D140F",
        c3="#D07A6A", c3_soft="#3A201C", notice="#2E2216", notice_border="#5E4329",
        sb1="#13361F", sb2="#0D2516", sb3="#0A1D11", sb_text="#CFE3D5", sb_muted="#A9C7B3", sb_faint="#7FA38C",
        sb_icon="#8FB79C", banner_mid="#1A3624", tint="#1F4E2E",
    ),
    "Midnight Sapphire": dict(  # deep navy + sapphire blue + cyan
        bg="#0A0F1E", card="#131A2D", raised="#1B2440", sunk="#0E1425", border="#2B375A", border_soft="#1F2944",
        hover="#232E4E", glass1="#18203A", glass2="#0F1528", text="#EAF0FF", muted="#9DA9C8", faint="#6A7699",
        a="#5B9BFF", a_strong="#2F62D6", a_deep="#1A3478", a_deep2="#142A60", a_mid="#3D73E6",
        a_light="#A9C8FF", a_lighter="#DFE9FF", a_text="#BFD3FF",
        g="#5EE0EE", g_light="#A8F0F7", g_dark="#1E95A6", g_text="#DDF8FB", g_soft="#0F2E36", on_g="#06202A",
        c3="#F48FB1", c3_soft="#3A1A2C", notice="#152038", notice_border="#33456E",
        sb1="#13245A", sb2="#0D1A42", sb3="#08112C", sb_text="#D2DCF5", sb_muted="#A3B4DC", sb_faint="#7083AE",
        sb_icon="#90A6D8", banner_mid="#142A60", tint="#1A3478",
    ),
    "Royal Plum": dict(        # aubergine + orchid + gold
        bg="#130913", card="#221324", raised="#2F1A33", sunk="#1A0E1B", border="#4A2B4F", border_soft="#37203B",
        hover="#3A2240", glass1="#2A182D", glass2="#190D1A", text="#F7EEF6", muted="#C6B0C3", faint="#8F778B",
        a="#C98BFF", a_strong="#8A45C8", a_deep="#4A1F6B", a_deep2="#3A1854", a_mid="#9D5BD6",
        a_light="#E4C4FF", a_lighter="#F4E8FF", a_text="#DDC4F2",
        g="#EBC05A", g_light="#F6DA92", g_dark="#A97B1A", g_text="#FBF0D6", g_soft="#33270F", on_g="#2A1A05",
        c3="#FF8F85", c3_soft="#3A1A1C", notice="#2A1824", notice_border="#5C3A50",
        sb1="#3A1656", sb2="#280E3E", sb3="#1A0829", sb_text="#EBDCF5", sb_muted="#C4A9DA", sb_faint="#937AAD",
        sb_icon="#BA9DD6", banner_mid="#33164A", tint="#4A1F6B",
    ),
    "Rose Noir": dict(         # charcoal + dusty rose + champagne
        bg="#110E10", card="#1E191C", raised="#2A2327", sunk="#161215", border="#3F3439", border_soft="#2F272B",
        hover="#352C31", glass1="#241E21", glass2="#151113", text="#F8EEF1", muted="#C2B0B6", faint="#87767C",
        a="#F38BAA", a_strong="#C4557A", a_deep="#6E2442", a_deep2="#561C34", a_mid="#DA6D90",
        a_light="#FFC4D5", a_lighter="#FFE8EF", a_text="#F7CBD8",
        g="#E9C7A2", g_light="#F5DFC7", g_dark="#B08860", g_text="#FBF1E6", g_soft="#33281E", on_g="#2B1D10",
        c3="#B9A4F2", c3_soft="#241E38", notice="#261C1F", notice_border="#574046",
        sb1="#3D1729", sb2="#2B101D", sb3="#1C0A13", sb_text="#F4DCE4", sb_muted="#D2A9B8", sb_faint="#A07686",
        sb_icon="#DBA5B8", banner_mid="#4A1B31", tint="#6E2442",
    ),
    "Aurora Teal": dict(       # deep teal + aqua + violet
        bg="#061315", card="#0E2124", raised="#153034", sunk="#0A1A1C", border="#25464B", border_soft="#1A3539",
        hover="#1C3B40", glass1="#12292C", glass2="#091719", text="#E8FBF8", muted="#9EC4BF", faint="#6A918B",
        a="#2DD4BF", a_strong="#0E9488", a_deep="#0B4F4A", a_deep2="#083D39", a_mid="#14B8A6",
        a_light="#99F6E4", a_lighter="#D7FBF4", a_text="#A9EADF",
        g="#A78BFA", g_light="#C9B8FD", g_dark="#6D4FD8", g_text="#EEE8FF", g_soft="#211A3D", on_g="#150C33",
        c3="#FB7F96", c3_soft="#3A1820", notice="#10262A", notice_border="#2E5258",
        sb1="#0C4140", sb2="#08302F", sb3="#052121", sb_text="#CFF4EE", sb_muted="#94CCC4", sb_faint="#62968F",
        sb_icon="#86CBC1", banner_mid="#0A3B3A", tint="#0B4F4A",
    ),
    "Graphite Amber": dict(    # warm espresso brown + gold
        bg="#1C150E", card="#271E14", raised="#32271A", sunk="#20180F", border="#4D3D27", border_soft="#3B2F1F",
        hover="#3A2E1F", glass1="#2C2217", glass2="#1F180F", text="#F8F1E4", muted="#C9B796", faint="#93805F",
        a="#F5A524", a_strong="#C2780A", a_deep="#5C3A06", a_deep2="#472D05", a_mid="#DB8E15",
        a_light="#FFD48C", a_lighter="#FFF0D3", a_text="#F8DBA9",
        g="#DCCBA8", g_light="#EEE3CB", g_dark="#93805F", g_text="#F8F1E4", g_soft="#30261A", on_g="#1C150E",
        c3="#F87171", c3_soft="#3A1A1A", notice="#2C2214", notice_border="#5C4828",
        sb1="#202024", sb2="#17171A", sb3="#0F0F11", sb_text="#E6E6E9", sb_muted="#A6A6AE", sb_faint="#74747C",
        sb_icon="#A6A6AE", banner_mid="#3A2B16", tint="#5C3A06",
        btn="#F5A524", btn_text="#1C150E", btn_hover="#FFB547",
    ),
}
DEFAULT_THEME = "Graphite Amber"


def _rgb(hex_color):
    h = hex_color.lstrip("#")
    return ",".join(str(int(h[i:i + 2], 16)) for i in (0, 2, 4))


_qp_theme = st.query_params.get("theme")
if "theme" not in st.session_state:
    st.session_state.theme = _qp_theme if _qp_theme in THEMES else DEFAULT_THEME
T = dict(THEMES[st.session_state.theme])
T.setdefault("btn", T["a_deep"]); T.setdefault("btn_text", "#FFFFFF"); T.setdefault("btn_hover", T["a_strong"])

# Python-side names (used inside HTML / charts)
BG, CARD_BG, CARD_RAISED, CARD_DARK = T["bg"], T["card"], T["raised"], T["sunk"]
BORDER, BORDER_SOFT = T["border"], T["border_soft"]
GREEN_DARK, GREEN_HOVER, GREEN_ACCENT = T["a_deep"], T["a_strong"], T["a_mid"]
GREEN_BRIGHT, GREEN_TEXT = T["a"], T["a_text"]
TAN, TAN_SOFT, RUST, RUST_SOFT = T["g"], T["g_soft"], T["c3"], T["c3_soft"]
NOTICE_BG, NOTICE_BDR = T["notice"], T["notice_border"]
TEXT, MUTED, FAINT = T["text"], T["muted"], T["faint"]

# text colour, soft fill, bar colour for each class (in class_names order)
CLASS_COLORS = [(GREEN_TEXT, GREEN_DARK, GREEN_BRIGHT), (TAN, TAN_SOFT, TAN), (RUST, RUST_SOFT, RUST)]

# =====================================================================
# Styles
# =====================================================================
ROOT_VARS = ":root {" + "".join(
    f"--{k.replace('_', '-')}:{v};--{k.replace('_', '-')}-rgb:{_rgb(v)};" for k, v in T.items()
) + f"""
  --sidebar:{T['sb2']}; --green-dark:{T['a_deep']}; --green-hover:{T['a_strong']}; --green:{T['a_mid']};
  --green-bright:{T['a']}; --green-text:{T['a_text']}; --tan:{T['g']}; --tan-soft:{T['g_soft']};
  --rust:{T['c3']}; --rust-soft:{T['c3_soft']};
}}"""

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp, button, input, textarea, select {
  font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: var(--bg) !important; color: var(--text); }

/* ---------- hide Streamlit's own chrome ---------- */
[data-testid="stDecoration"], [data-testid="stStatusWidget"], [data-testid="stToolbarActions"],
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], #MainMenu, footer { display: none !important; }
/* sidebar always stays open: hide the collapse arrow, keep the re-open arrow visible just in case */
[data-testid="stSidebarCollapseButton"] { display: none !important; }
[data-testid="stExpandSidebarButton"] { display: flex !important; background: var(--a-deep) !important;
  border: 1px solid var(--a-mid) !important; border-radius: 9px !important; }
[data-testid="stExpandSidebarButton"] svg { color: #FFFFFF !important; fill: #FFFFFF !important; }
[data-testid="stHeader"] { background: transparent !important; height: 2.5rem; }

/* ---------- page width ---------- */
.block-container, [data-testid="stMainBlockContainer"] {
  max-width: 1240px !important; padding-top: 1.6rem !important; padding-bottom: 3rem !important;
}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: var(--sidebar) !important; border-right: 1px solid var(--border-soft) !important; }
[data-testid="stSidebar"] * { color: var(--text); }
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 0.6rem; }
.sb-brand { display:flex; align-items:center; gap:12px; padding: 4px 4px 18px 4px; border-bottom: 1px solid var(--border-soft); margin-bottom: 18px; }
.sb-logo { width:40px; height:40px; border-radius:11px; background: var(--green-dark); border:1px solid var(--green);
           display:flex; align-items:center; justify-content:center; flex-shrink:0; }
.sb-name { font-size: 1.2rem; font-weight: 800; letter-spacing: -0.02em; line-height:1.1; }
.sb-tag  { font-size: 0.72rem; color: var(--muted) !important; margin-top: 3px; }
.sb-label { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase;
            color: var(--faint) !important; margin: 4px 0 8px 6px; }

/* navigation = styled radio group */
[data-testid="stSidebar"] [data-testid="stRadio"] > label { display: none !important; }
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]),
[data-testid="stSidebar"] [data-testid="stRadio"], [data-testid="stSidebar"] [data-testid="stRadio"] > div { width: 100% !important; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 3px !important; width: 100% !important; align-items: stretch !important; }
[data-testid="stSidebar"] [role="radiogroup"] > div { width: 100% !important; display: flex !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] {
  display: flex !important; flex: 1 1 auto; width: 100% !important; box-sizing: border-box; margin: 0 !important; padding: 10px 12px !important; border-radius: 9px;
  border: 1px solid transparent; cursor: pointer; transition: background .15s ease;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) { display: none !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] p { font-size: 0.92rem !important; font-weight: 500; color: var(--muted) !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover { background: var(--card); }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] { background: var(--green-dark); border-color: var(--green); }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p { color: #fff !important; font-weight: 600; }

.sb-card { background: var(--card); border: 1px solid var(--border-soft); border-radius: 12px; padding: 14px; margin-top: 18px; }
.sb-row { display:flex; justify-content:space-between; align-items:center; font-size: 0.8rem; padding: 5px 0; }
.sb-row span:first-child { color: var(--muted) !important; }
.sb-row b { font-weight: 600; }
.sb-dot { display:inline-block; width:7px; height:7px; border-radius:50%; background: var(--green-bright); margin-right:6px;
          box-shadow: 0 0 0 3px rgba(var(--a-rgb),.18); }
.sb-foot { font-size: 0.7rem; color: var(--faint) !important; margin-top: 18px; line-height: 1.5; padding-left: 4px; }


/* ---------- dark green sidebar ---------- */
[data-testid="stSidebar"] { background: linear-gradient(180deg, var(--sb1) 0%, var(--sb2) 100%) !important;
                            border-right: 1px solid var(--a-deep) !important; }
[data-testid="stSidebar"] .sb-brand { border-bottom-color: rgba(var(--a-text-rgb),0.14); }
[data-testid="stSidebar"] .sb-logo { background: rgba(255,255,255,0.06); border-color: rgba(var(--a-text-rgb),0.35); }
[data-testid="stSidebar"] .sb-tag, [data-testid="stSidebar"] .sb-row span:first-child { color: var(--sb-muted) !important; }
[data-testid="stSidebar"] .sb-label, [data-testid="stSidebar"] .sb-foot { color: var(--sb-faint) !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] p { color: var(--sb-text) !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover { background: rgba(255,255,255,0.06) !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
  background: var(--a-strong) !important; border-color: var(--a) !important; box-shadow: 0 4px 14px rgba(0,0,0,0.25); }
[data-testid="stSidebar"] .sb-card { background: rgba(0,0,0,0.22); border-color: rgba(var(--a-text-rgb),0.14); }
[data-testid="stSidebarCollapseButton"] svg, [data-testid="stSidebarHeader"] svg { color: var(--sb-muted) !important; fill: var(--sb-muted) !important; }

/* ---------- page header ---------- */
.page-head { display:flex; justify-content:space-between; align-items:flex-end; gap: 16px; margin: 0 0 18px 0;
             padding-bottom: 16px; border-bottom: 1px solid var(--border-soft); }
.page-eyebrow { font-size: 0.72rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: var(--green); }
.page-title { font-size: 1.75rem; font-weight: 800; letter-spacing: -0.025em; margin-top: 4px; line-height: 1.15; color: var(--text); }
.page-sub { color: var(--muted); font-size: 0.92rem; margin-top: 6px; }
.page-badge { display:inline-flex; align-items:center; gap:6px; font-size: 0.74rem; font-weight: 600; white-space: nowrap;
              color: var(--green-text); background: var(--green-dark); border: 1px solid var(--green); border-radius: 999px; padding: 6px 12px; }

/* ---------- cards (keyed bordered containers) ---------- */
[class*="st-key-card_"] {
  background: var(--card) !important; border: 1px solid var(--border-soft) !important;
  border-radius: 14px !important; padding: 18px 20px !important;
  box-shadow: 0 1px 0 rgba(255,255,255,0.02) inset, 0 8px 24px rgba(0,0,0,0.18);
}
.card-title { display:flex; align-items:center; gap: 10px; margin-bottom: 8px; }
[data-testid="stHeaderActionElements"], .stMarkdown h1 a, .stMarkdown h2 a, .stMarkdown h3 a, .stMarkdown h4 a { display: none !important; }
.card-icon { width: 32px; height: 32px; border-radius: 9px; background: var(--sunk); border: 1px solid var(--border-soft);
             display:flex; align-items:center; justify-content:center; flex-shrink: 0; }
.card-title h4 { margin: 0 !important; padding: 0 !important; font-size: 0.98rem !important; font-weight: 700 !important; color: var(--text) !important; }
.card-title .sub { font-size: 0.78rem; color: var(--muted); margin-top: 1px; }
.card-step { margin-left:auto; white-space: nowrap; align-self:flex-start; margin-top:4px; font-size: 0.68rem; font-weight: 700; color: var(--faint); letter-spacing: .08em; }

/* ---------- inputs ---------- */
[data-testid="stWidgetLabel"] p, label p { font-size: 0.8rem !important; color: var(--muted) !important; font-weight: 500 !important; }
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {
  background: var(--sunk) !important; border: 1px solid var(--border) !important; border-radius: 9px !important;
}
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within, [data-baseweb="textarea"]:focus-within {
  border-color: var(--green) !important; box-shadow: 0 0 0 3px rgba(var(--a-mid-rgb),.22) !important;
}
[data-baseweb="input"] input, [data-baseweb="select"] div { color: var(--text) !important; }
[data-testid="stNumberInput"] button { background: var(--sunk) !important; border: none !important; }
[data-testid="stRadio"] [role="radiogroup"] label div:first-child[class] { border-color: var(--green) !important; }

/* inner input boxes and file chips follow the theme (not the config colour) */
[data-baseweb="input"] input, [data-baseweb="base-input"], [data-baseweb="textarea"] textarea { background: transparent !important; }
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] > div, [data-testid="stFileChip"] { background: var(--sunk) !important; }
[data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"], [data-testid="stSelectbox"] div[role="group"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stCameraInputWebcamStyledBox"] {
  background: var(--sunk) !important; border-color: var(--border) !important; }
[data-testid="stTextInputRootElement"]:focus-within, [data-testid="stNumberInputContainer"]:focus-within {
  border-color: var(--a-mid) !important; }
body { background: var(--bg) !important; }
[data-testid="stTab"] { color: var(--muted) !important; }
[data-testid="stTab"][aria-selected="true"], [data-testid="stTab"][aria-selected="true"] p { color: var(--a) !important; }
[data-testid="stTabs"] [role="tablist"] > div:not([data-testid]) { background-color: var(--a) !important; }

/* dropdown menus follow the theme */
[data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] ul, [data-baseweb="menu"] {
  background: var(--raised) !important; border: 1px solid var(--border) !important; }
[data-baseweb="popover"] li[aria-selected="true"], [data-baseweb="popover"] li:hover { background: var(--hover) !important; }
[data-testid="stSidebar"] [data-baseweb="select"] > div { background: rgba(0,0,0,0.25) !important; border-color: rgba(var(--a-text-rgb),0.25) !important; }

/* tabs */
[data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border-soft) !important; }
[data-baseweb="tab"] { background: transparent !important; padding: 8px 14px !important; }
[data-baseweb="tab"] p { font-size: 0.86rem !important; font-weight: 600 !important; color: var(--muted) !important; }
[data-baseweb="tab"][aria-selected="true"] p { color: var(--text) !important; }
[data-baseweb="tab-highlight"] { background: var(--green-bright) !important; height: 2px !important; }
[data-baseweb="tab-border"] { display: none !important; }

/* file uploader */
[data-testid="stFileUploaderDropzone"] {
  background: var(--sunk) !important; border: 1.5px dashed var(--border) !important; border-radius: 12px !important; padding: 26px 16px !important;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--green) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] * { color: var(--muted) !important; }
[data-testid="stFileUploaderFile"] { background: var(--sunk); border-radius: 9px; }
[data-testid="stCameraInput"] > div { border-radius: 12px; overflow: hidden; }

/* buttons */
.stButton > button, [data-testid="stDownloadButton"] button, [data-testid="stFileUploaderDropzone"] button,
[data-testid="stCameraInput"] button {
  background: var(--raised) !important; color: var(--text) !important; border: 1px solid var(--border) !important;
  border-radius: 9px !important; font-weight: 600 !important; font-size: 0.86rem !important; padding: 9px 16px !important;
  transition: all .15s ease;
}
.stButton > button:hover, [data-testid="stDownloadButton"] button:hover { border-color: var(--green) !important; background: var(--hover) !important; }
.stButton > button[kind="primary"], [data-testid="stDownloadButton"] button,
[data-testid="stFileUploaderDropzone"] button {
  background: var(--green-dark) !important; border-color: var(--green) !important;
}
.stButton > button[kind="primary"]:hover, [data-testid="stDownloadButton"] button:hover { background: var(--green-hover) !important; }
.stButton > button[kind="primary"] { padding: 12px 16px !important; font-size: 0.95rem !important; }
.stButton > button:disabled { opacity: .75; }

/* expanders */
[data-testid="stExpander"] details { background: var(--sunk) !important; border: 1px solid var(--border-soft) !important; border-radius: 11px !important; }
[data-testid="stExpander"] summary p { font-size: 0.88rem !important; font-weight: 600 !important; color: var(--text) !important; }

/* images */
[data-testid="stImage"] img, [data-testid="stImage"] { border-radius: 10px; }
[data-testid="stImageCaption"], [data-testid="caption"] { color: var(--muted) !important; font-size: 0.76rem !important; }

/* dataframes & charts */
[data-testid="stDataFrame"] { border: 1px solid var(--border-soft); border-radius: 10px; overflow: hidden; }

/* chat */
[data-testid="stChatMessage"] { background: var(--card) !important; border: 1px solid var(--border-soft); border-radius: 12px; padding: 12px 14px !important; }
[data-testid="stChatInput"] > div { background: var(--card) !important; border: 1px solid var(--border) !important; border-radius: 12px !important; }
[data-testid="stChatInput"] textarea { color: var(--text) !important; }
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: var(--bg) !important; }

/* ---------- custom components ---------- */
.notice { display:flex; gap: 10px; align-items:flex-start; background: var(--notice); border: 1px solid var(--notice-border);
          border-radius: 11px; padding: 11px 14px; font-size: 0.84rem; color: var(--text); line-height: 1.5; margin-bottom: 16px; }
.notice b { color: var(--tan); }
.notice.warn { margin: 12px 0 0 0; }

.hero { display:flex; justify-content:space-between; align-items:center; gap: 18px; }
.eyebrow { font-size: 0.7rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: var(--faint); }
.hero-title { font-size: 2.1rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.1; margin-top: 6px; }
.hero-sub { color: var(--muted); font-size: 0.85rem; margin-top: 6px; }
.badges { display:flex; flex-wrap: wrap; gap: 6px; margin-top: 14px; }
.badge { display:inline-flex; align-items:center; gap:6px; font-size: 0.74rem; font-weight: 600; border-radius: 999px;
         padding: 5px 11px; border: 1px solid var(--border); background: var(--sunk); color: var(--text); }
.badge.ok   { color: var(--green-text); background: var(--green-dark); border-color: var(--green); }
.badge.warn { color: var(--tan); background: var(--tan-soft); border-color: var(--notice-border); }
.ring { position: relative; width: 116px; height: 116px; flex-shrink: 0; }
.ring-label { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; }
.ring-label b { font-size: 1.45rem; font-weight: 800; letter-spacing: -0.02em; }
.ring-label span { font-size: 0.66rem; color: var(--muted); text-transform: uppercase; letter-spacing: .08em; margin-top: 1px; }

.pbar { margin: 12px 0 2px 0; }
.pbar-head { display:flex; justify-content:space-between; font-size: 0.86rem; margin-bottom: 6px; }
.pbar-head span:first-child { font-weight: 600; }
.pbar-head span:last-child { color: var(--muted); font-variant-numeric: tabular-nums; }
.pbar-track { height: 8px; border-radius: 999px; background: var(--sunk); border: 1px solid var(--border-soft); overflow: hidden; }
.pbar-fill { height: 100%; border-radius: 999px; }

.stats { display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 10px; }
.stats.three { grid-template-columns: repeat(3, minmax(0,1fr)); }
.stat { background: var(--sunk); border: 1px solid var(--border-soft); border-radius: 11px; padding: 12px 14px; }
.stat .k { font-size: 0.7rem; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; }
.stat .v { font-size: 1.35rem; font-weight: 800; letter-spacing: -0.02em; margin-top: 4px; }
.stat .s { font-size: 0.72rem; color: var(--faint); margin-top: 2px; }

.guide { display:flex; gap: 12px; align-items:flex-start; }
.guide p { margin: 0; font-size: 0.9rem; line-height: 1.6; }
.note { color: var(--muted); font-size: 0.78rem; line-height: 1.5; margin-top: 8px; }

.tbl { width: 100%; border-collapse: collapse; font-size: 0.84rem; border: none !important; }
.tbl th, .tbl td { border-left: none !important; border-right: none !important; border-top: none !important; }
.tbl th { text-align: left; font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: .06em;
          color: var(--faint); padding: 8px 10px; border-bottom: 1px solid var(--border); }
.tbl td { padding: 10px 10px; border-bottom: 1px solid var(--border-soft); color: var(--text); vertical-align: top; }
.tbl tr:last-child td { border-bottom: none; }
.tbl td.num { font-variant-numeric: tabular-nums; }
.tag { display:inline-block; font-size: 0.7rem; font-weight: 600; padding: 2px 8px; border-radius: 6px; background: var(--sunk);
       border: 1px solid var(--border-soft); color: var(--muted); white-space: nowrap; }

.empty { text-align:center; padding: 34px 18px 26px 18px; }
.empty-icon { width: 64px; height: 64px; border-radius: 18px; margin: 0 auto 14px auto; background: var(--sunk);
              border: 1px solid var(--border-soft); display:flex; align-items:center; justify-content:center; }
.empty h3 { font-size: 1.15rem !important; font-weight: 700 !important; margin: 0 0 6px 0 !important; padding: 0 !important; }
.empty p { color: var(--muted); font-size: 0.88rem; max-width: 420px; margin: 0 auto; line-height: 1.55; }
.steps { display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 10px; margin-top: 22px; text-align:left; }
.step { background: var(--sunk); border: 1px solid var(--border-soft); border-radius: 11px; padding: 12px; }
.step .n { width: 22px; height: 22px; border-radius: 7px; background: var(--green-dark); border: 1px solid var(--green);
           color: var(--green-text); font-size: 0.72rem; font-weight: 700; display:flex; align-items:center; justify-content:center; }
.step .t { font-size: 0.82rem; font-weight: 600; margin-top: 8px; }
.step .d { font-size: 0.72rem; color: var(--muted); margin-top: 2px; line-height: 1.4; }
.feature-list { display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 8px 16px; margin-top: 18px; text-align:left; }
.feature { display:flex; gap: 8px; align-items:center; font-size: 0.8rem; color: var(--muted); }

.ctx { display:flex; align-items:center; gap: 10px; background: var(--sunk); border: 1px solid var(--border-soft);
       border-radius: 11px; padding: 11px 13px; font-size: 0.84rem; }
.ctx b { color: var(--text); }


/* =================== STYLISH LAYER =================== */
@keyframes fadeUp { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@keyframes shine  { 0% { transform: translateX(-100%); } 100% { transform: translateX(250%); } }
@keyframes pulse  { 0%,100% { box-shadow: 0 0 0 0 rgba(var(--a-rgb),.45); } 50% { box-shadow: 0 0 0 10px rgba(var(--a-rgb),0); } }
@keyframes drawRing { from { stroke-dasharray: 0 999; } }
@keyframes floaty { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-5px); } }
@keyframes growBar { from { width: 0; } }

/* glowing background */
.stApp {
  background:
    radial-gradient(900px 500px at 12% -5%, rgba(var(--a-mid-rgb),0.20), transparent 60%),
    radial-gradient(700px 500px at 100% 10%, rgba(var(--g-rgb),0.10), transparent 60%),
    radial-gradient(800px 600px at 60% 110%, rgba(var(--a-mid-rgb),0.10), transparent 60%),
    var(--bg) !important;
  background-attachment: fixed !important;
}
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background: transparent !important; }

/* hero banner page header */
.banner {
  position: relative; overflow: hidden; border-radius: 20px; padding: 26px 30px; margin-bottom: 22px;
  background: linear-gradient(120deg, rgba(var(--a-deep-rgb),0.95) 0%, rgba(var(--banner-mid-rgb),0.92) 45%, rgba(var(--raised-rgb),0.92) 100%);
  border: 1px solid rgba(var(--a-rgb),0.35);
  box-shadow: 0 18px 50px rgba(0,0,0,0.35), inset 0 1px 0 rgba(255,255,255,0.06);
  animation: fadeUp .5s ease both;
}
.banner::before {   /* dotted grid */
  content: ""; position: absolute; inset: 0; opacity: .18;
  background-image: radial-gradient(rgba(var(--a-text-rgb),0.9) 1px, transparent 1px); background-size: 18px 18px;
  mask-image: linear-gradient(90deg, transparent 35%, #000 100%); -webkit-mask-image: linear-gradient(90deg, transparent 35%, #000 100%);
}
.banner::after {    /* glow orb */
  content: ""; position: absolute; width: 320px; height: 320px; right: -80px; top: -150px; border-radius: 50%;
  background: radial-gradient(circle, rgba(var(--a-rgb),0.45), transparent 65%); filter: blur(8px);
}
.banner-inner { position: relative; z-index: 1; display:flex; justify-content:space-between; align-items:center; gap: 20px; }
.banner .page-eyebrow { color: var(--a-light); display:inline-flex; align-items:center; gap:8px; }
.banner .page-eyebrow::before { content:""; width: 18px; height: 2px; background: var(--a); border-radius: 2px; }
.banner .page-title {
  font-size: 2.15rem; margin-top: 6px;
  background: linear-gradient(90deg, #FFFFFF 0%, var(--a-lighter) 45%, var(--g-light) 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.banner .page-sub { color: var(--sb-text); max-width: 640px; }
.banner-art { width: 86px; height: 86px; border-radius: 24px; flex-shrink: 0; display:flex; align-items:center; justify-content:center;
  background: linear-gradient(145deg, rgba(255,255,255,0.14), rgba(255,255,255,0.03)); border: 1px solid rgba(var(--a-text-rgb),0.35);
  backdrop-filter: blur(6px); box-shadow: 0 10px 30px rgba(0,0,0,0.3); animation: floaty 4s ease-in-out infinite; }
.banner .page-badge { background: rgba(0,0,0,0.25); border-color: rgba(var(--a-rgb),0.6); margin-top: 12px; }

/* glass cards with hover glow */
[class*="st-key-card_"] {
  background: linear-gradient(160deg, rgba(var(--glass1-rgb),0.78), rgba(var(--glass2-rgb),0.78)) !important;
  backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
  border: 1px solid rgba(var(--border-rgb),0.45) !important;
  animation: fadeUp .45s ease both;
  transition: border-color .2s ease, box-shadow .2s ease, transform .2s ease;
}
[class*="st-key-card_"]:hover {
  border-color: rgba(var(--a-rgb),0.55) !important;
  box-shadow: 0 0 0 1px rgba(var(--a-rgb),0.15), 0 14px 40px rgba(0,0,0,0.35), 0 0 30px rgba(var(--a-mid-rgb),0.12) !important;
}
.card-icon { background: linear-gradient(145deg, var(--a-deep), var(--a-deep2)) !important; border-color: rgba(var(--a-rgb),0.45) !important;
             box-shadow: 0 4px 12px rgba(var(--a-deep-rgb),0.45); }
.card-icon svg { stroke: var(--a-text); }
.card-step { color: var(--a-light) !important; background: rgba(var(--a-deep-rgb),0.55); border: 1px solid rgba(var(--a-rgb),0.35);
             padding: 3px 8px; border-radius: 999px; font-size: 0.62rem !important; }

/* result hero: gradient frame + glowing ring */
[class*="st-key-card_result"] {
  background: linear-gradient(135deg, rgba(var(--a-deep-rgb),0.55), rgba(var(--card-rgb),0.85) 55%) !important;
  border-color: rgba(var(--a-rgb),0.5) !important;
  box-shadow: 0 20px 60px rgba(0,0,0,0.35), 0 0 40px rgba(var(--a-mid-rgb),0.18) !important;
}
.hero-title { font-size: 2.6rem !important; text-shadow: 0 0 30px rgba(var(--a-rgb),0.35); }
.ring svg circle:last-of-type { animation: drawRing 1.2s cubic-bezier(.2,.8,.2,1) both; filter: drop-shadow(0 0 8px rgba(var(--a-rgb),0.6)); }
.ring { filter: drop-shadow(0 8px 20px rgba(0,0,0,0.35)); }

/* probability bars: gradient + shine */
.pbar-track { height: 10px !important; background: rgba(0,0,0,0.35) !important; }
.pbar-fill { position: relative; overflow: hidden; animation: growBar 1s cubic-bezier(.2,.8,.2,1) both;
             box-shadow: 0 0 12px rgba(var(--a-rgb),0.35); }
.pbar-fill::after { content:""; position:absolute; top:0; bottom:0; width: 40%;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,0.35), transparent); animation: shine 2.4s ease-in-out infinite; }

/* stat tiles: accent line + hover */
.stat { position: relative; overflow: hidden; background: linear-gradient(160deg, rgba(0,0,0,0.25), rgba(0,0,0,0.12)) !important;
        transition: transform .2s ease, border-color .2s ease; }
.stat::before { content:""; position:absolute; left:0; top:0; right:0; height: 2px;
                background: linear-gradient(90deg, var(--a), var(--g)); opacity: .8; }
.stat:hover { transform: translateY(-2px); border-color: rgba(var(--a-rgb),0.5) !important; }
.stat .v { background: linear-gradient(90deg, #FFFFFF, var(--a-lighter)); -webkit-background-clip: text; background-clip: text; color: transparent; }

/* buttons: gradient primary with glow */
.stButton > button[kind="primary"], [data-testid="stDownloadButton"] button {
  background: linear-gradient(135deg, var(--a-strong) 0%, var(--a-deep) 100%) !important; border: 1px solid rgba(var(--a-rgb),0.7) !important;
  box-shadow: 0 8px 22px rgba(var(--a-deep-rgb),0.45), inset 0 1px 0 rgba(255,255,255,0.12) !important; color: #fff !important;
}
.stButton > button:hover, [data-testid="stDownloadButton"] button:hover { transform: translateY(-1px); }
.stButton > button[kind="primary"]:hover, [data-testid="stDownloadButton"] button:hover {
  box-shadow: 0 12px 30px rgba(var(--a-strong-rgb),0.55), 0 0 0 3px rgba(var(--a-rgb),0.15) !important;
}
.stButton > button[kind="primary"]:disabled { background: rgba(var(--a-deep-rgb),0.4) !important; box-shadow: none !important; }

/* sidebar extras */
.sb-logo { animation: pulse 2.8s ease-in-out infinite; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
  background: linear-gradient(90deg, var(--a-strong), var(--a-deep)) !important; position: relative;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"]::before {
  content:""; position:absolute; left: -1px; top: 8px; bottom: 8px; width: 3px; border-radius: 3px; background: var(--a-light);
  box-shadow: 0 0 10px var(--a);
}
.sb-dot { animation: pulse 2s ease-in-out infinite; }

/* empty states */
.empty-icon { background: linear-gradient(145deg, var(--a-deep), var(--a-deep2)) !important; border-color: rgba(var(--a-rgb),0.45) !important;
              animation: floaty 3.5s ease-in-out infinite; box-shadow: 0 10px 30px rgba(var(--a-deep-rgb),0.45); }
.empty-icon svg { stroke: var(--a-text); }
.step { transition: transform .2s ease, border-color .2s ease; }
.step:hover { transform: translateY(-3px); border-color: rgba(var(--a-rgb),0.5) !important; }

/* chat bubbles: user on the right in green */
[data-testid="stChatMessage"] { animation: fadeUp .35s ease both; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {
  flex-direction: row-reverse; width: 80% !important; margin-left: auto !important; box-sizing: border-box;
  background: linear-gradient(135deg, var(--a-strong), var(--a-deep)) !important; border-color: rgba(var(--a-rgb),0.55) !important;
}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid="stChatMessageContent"] { text-align: right; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) { width: 90% !important; box-sizing: border-box; }
[data-testid="stChatMessageAvatarCustom"] { background: linear-gradient(145deg, var(--a-deep), var(--a-deep2)) !important; border-radius: 9px !important; }

/* tabs pill style */
[data-baseweb="tab-list"] { background: rgba(0,0,0,0.25); padding: 4px; border-radius: 11px; border: 1px solid var(--border-soft) !important; }
[data-baseweb="tab"] { border-radius: 8px !important; }
[data-baseweb="tab"][aria-selected="true"] { background: linear-gradient(135deg, var(--a-strong), var(--a-deep)) !important; }
[data-baseweb="tab"][aria-selected="true"] p { color: #fff !important; }
[data-baseweb="tab-highlight"] { display: none !important; }

/* images */
[data-testid="stImage"] img { box-shadow: 0 10px 26px rgba(0,0,0,0.35); transition: transform .25s ease; }
[data-testid="stImage"] img:hover { transform: scale(1.02); }

/* custom scrollbar */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: var(--raised); border-radius: 10px; border: 2px solid var(--bg); }
::-webkit-scrollbar-thumb:hover { background: var(--a-mid); }

@media (max-width: 900px) {
  .stats { grid-template-columns: repeat(2, minmax(0,1fr)); }
  .steps { grid-template-columns: repeat(2, minmax(0,1fr)); }
  .hero { flex-direction: column; align-items: flex-start; }
}
"""
st.markdown(f"<style>{ROOT_VARS}{CSS}</style>", unsafe_allow_html=True)


# =====================================================================
# Icons (inline SVG, Lucide-style)
# =====================================================================
ICON_PATHS = {
    "logo":    '<path d="M6 18h8"/><path d="M3 22h18"/><path d="M14 22a7 7 0 1 0 0-14h-1"/><path d="M9 14h2"/>'
               '<path d="M9 12a2 2 0 0 1-2-2V6h6v4a2 2 0 0 1-2 2Z"/><path d="M12 6V3a1 1 0 0 0-1-1H9a1 1 0 0 0-1 1v3"/>',
    "user":    '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "image":   '<rect width="18" height="18" x="3" y="3" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.1-3.1a2 2 0 0 0-2.8 0L6 21"/>',
    "clip":    '<rect width="8" height="4" x="8" y="2" rx="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><path d="M12 11h4"/><path d="M12 16h4"/><path d="M8 11h.01"/><path d="M8 16h.01"/>',
    "activity":'<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "eye":     '<path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/>',
    "steth":   '<path d="M11 2v2"/><path d="M5 2v2"/><path d="M5 3H4a2 2 0 0 0-2 2v4a6 6 0 0 0 12 0V5a2 2 0 0 0-2-2h-1"/><path d="M8 15a6 6 0 0 0 12 0v-3"/><circle cx="20" cy="10" r="2"/>',
    "file":    '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M10 13H8"/><path d="M16 17H8"/><path d="M16 13h-2"/>',
    "alert":   '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "check":   '<path d="M20 6 9 17l-5-5"/>',
    "chat":    '<path d="M7.9 20A9 9 0 1 0 4 16.1L2 22Z"/>',
    "db":      '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/>',
    "chart":   '<path d="M3 3v16a2 2 0 0 0 2 2h16"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "layers":  '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>',
    "brain":   '<path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/><path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/><path d="M12 5v13"/>',
    "shield":  '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>',
    "scan":    '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M7 12h10"/>',
}


def icon(name, size=17, color=GREEN_ACCENT, stroke=1.9):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round">{ICON_PATHS[name]}</svg>')


# =====================================================================
# Small UI helpers
# =====================================================================
def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def card(key):
    """A real card: a bordered Streamlit container styled through its key."""
    return st.container(border=True, key=f"card_{key}")


def card_title(icon_name, title, sub="", step=""):
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    step_html = f'<div class="card-step">{step}</div>' if step else ""
    html(f'<div class="card-title"><div class="card-icon">{icon(icon_name, 16)}</div>'
         f'<div><h4>{title}</h4>{sub_html}</div>{step_html}</div>')


PAGE_ART = {"Diagnostics": "scan", "Assistant": "chat", "Records": "db", "Model": "brain", "Reasoning": "layers"}


def page_header(eyebrow, title, sub, badge=None):
    badge_html = f'<span class="page-badge">{badge}</span>' if badge else ""
    art = icon(PAGE_ART.get(eyebrow, "logo"), 40, T["a_lighter"], 1.6)
    html(f'<div class="banner"><div class="banner-inner"><div><div class="page-eyebrow">{eyebrow}</div>'
         f'<div class="page-title">{title}</div><div class="page-sub">{sub}</div>{badge_html}</div>'
         f'<div class="banner-art">{art}</div></div></div>')


def stats(items, three=False):
    tiles = "".join(f'<div class="stat"><div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>'
                    for k, v, s in items)
    html(f'<div class="stats{" three" if three else ""}">{tiles}</div>')


def badge(text, kind=""):
    return f'<span class="badge {kind}">{text}</span>'


def ring(value, color):
    r, c = 46, 2 * np.pi * 46
    return (f'<div class="ring"><svg width="116" height="116" viewBox="0 0 116 116">'
            f'<circle cx="58" cy="58" r="{r}" fill="none" stroke="{CARD_DARK}" stroke-width="10"/>'
            f'<circle cx="58" cy="58" r="{r}" fill="none" stroke="{color}" stroke-width="10" stroke-linecap="round" '
            f'stroke-dasharray="{c * value:.1f} {c:.1f}" transform="rotate(-90 58 58)"/></svg>'
            f'<div class="ring-label"><b>{value:.0%}</b><span>confidence</span></div></div>')


def prob_bars(probs, names):
    out = ""
    for i in np.argsort(probs)[::-1]:
        bar = CLASS_COLORS[i % len(CLASS_COLORS)][2]
        out += (f'<div class="pbar"><div class="pbar-head"><span>{names[i]}</span><span>{probs[i]:.1%}</span></div>'
                f'<div class="pbar-track"><div class="pbar-fill" style="width:{probs[i] * 100:.1f}%;background:{bar};"></div></div></div>')
    html(out)


# =====================================================================
# Model
# =====================================================================
@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model(APP_DIR / "skinai_model.keras")
    with open(APP_DIR / "class_names.json") as f:
        class_names = json.load(f)
    return model, class_names


try:
    model, class_names = load_model_and_classes()
except Exception as e:
    st.error(f"Could not load model files. Make sure skinai_model.keras and "
             f"class_names.json are next to app.py.\n\nDetails: {e}")
    st.stop()


# Rule-based expert system: plain-language next steps per class (not a diagnosis)
CLASS_ADVICE = {
    "Acne": {
        "tip": "Gentle cleansing, non-comedogenic products, and a consistent skincare routine often help mild acne.",
        "see_doctor_if": "it is painful, cystic, leaves scarring, or does not improve after a few weeks.",
    },
    "Eczema": {
        "tip": "Regular moisturizing and avoiding known triggers can help manage mild eczema.",
        "see_doctor_if": "the area spreads quickly, oozes, is very itchy, or keeps coming back.",
    },
    "Psoriasis": {
        "tip": "Psoriasis usually needs a dermatologist's guidance to pick the right treatment.",
        "see_doctor_if": "patches are spreading, painful, cracking, or affecting your joints.",
    },
}


def guide_parts(predicted_class, confidence):
    advice = CLASS_ADVICE.get(predicted_class)
    if confidence < LOW_CONFIDENCE or advice is None:
        return None, ("The result isn't confident enough to go on. Please show this image "
                      "to a dermatologist for a proper diagnosis.")
    return advice["tip"], advice["see_doctor_if"]


def guide_text(predicted_class, confidence):
    r = st.session_state.get("reasoning")
    if r:
        lines = [kb.ADVICE_TEXT[f] for f in kb.ADVICE_TEXT if f in r["known"]]
        if lines:
            return " ".join(lines)
    tip, rest = guide_parts(predicted_class, confidence)
    return rest if tip is None else f"{tip} See a doctor if {rest}"


# =====================================================================
# Sidebar
# =====================================================================
NAV = ["Analyze", "Assistant", "Reasoning", "Patient Records", "Model Insights"]
NAV_ICONS = ["scan", "chat", "layers", "db", "chart"]

SKIN_TIPS = [
    "Apply moisturiser within 3 minutes of bathing to lock in water — it helps eczema-prone skin.",
    "Use a broad-spectrum SPF 30+ sunscreen daily, even on cloudy days.",
    "Don't pop pimples — it pushes bacteria deeper and can leave scars.",
    "Lukewarm showers are kinder to dry skin than hot ones.",
    "Stress can trigger psoriasis and eczema flares — sleep and rest matter.",
    "Change pillowcases often if you have acne on your face.",
    "Pat skin dry with a towel instead of rubbing it.",
    "Choose fragrance-free products if your skin is sensitive.",
]


def _nav_icon_css():
    """Give each navigation item its own icon (SVG used as a CSS mask)."""
    from urllib.parse import quote
    rules = []
    for n, name in enumerate(NAV_ICONS, start=1):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="black" '
               f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICON_PATHS[name]}</svg>')
        url = f'url("data:image/svg+xml,{quote(svg)}")'
        rules.append(f'[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child({n}) [data-testid="stRadioOption"]::after '
                     f'{{ -webkit-mask-image: {url}; mask-image: {url}; }}')
    return "\n".join(rules)


SIDEBAR_CSS = """
[data-testid="stSidebar"] {
  background:
    radial-gradient(260px 220px at 0% 0%, rgba(var(--a-rgb),0.28), transparent 70%),
    radial-gradient(240px 260px at 100% 100%, rgba(var(--g-rgb),0.14), transparent 70%),
    linear-gradient(180deg, var(--sb1) 0%, var(--sb2) 55%, var(--sb3) 100%) !important;
}
[data-testid="stSidebar"]::before {
  content: ""; position: absolute; inset: 0 0 auto 0; height: 230px; pointer-events: none; opacity: .22;
  background-image: radial-gradient(rgba(var(--a-text-rgb),0.9) 1px, transparent 1px); background-size: 16px 16px;
  mask-image: linear-gradient(180deg, #000, transparent); -webkit-mask-image: linear-gradient(180deg, #000, transparent);
}
/* brand */
.sbx-brand { position: relative; display:flex; align-items:center; gap: 13px; padding: 16px 14px; margin: 0 0 20px 0;
  border-radius: 16px; background: linear-gradient(135deg, rgba(255,255,255,0.10), rgba(255,255,255,0.02));
  border: 1px solid rgba(var(--a-text-rgb),0.22); box-shadow: 0 10px 30px rgba(0,0,0,0.30), inset 0 1px 0 rgba(255,255,255,0.08); }
.sbx-logo { position: relative; width: 46px; height: 46px; border-radius: 14px; flex-shrink: 0; display:flex; align-items:center; justify-content:center;
  background: linear-gradient(145deg, var(--a), var(--a-strong)); box-shadow: 0 0 0 4px rgba(var(--a-rgb),0.15), 0 8px 22px rgba(var(--a-strong-rgb),0.6);
  animation: pulse 2.8s ease-in-out infinite; }
.sbx-name { font-size: 1.35rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1;
  background: linear-gradient(90deg, #FFFFFF, var(--a-lighter)); -webkit-background-clip: text; background-clip: text; color: transparent !important; }
.sbx-tag { font-size: 0.72rem; color: var(--sb-muted) !important; margin-top: 5px; }
.sbx-ver { position: absolute; top: 10px; right: 10px; font-size: 0.6rem; font-weight: 700; letter-spacing: .06em;
  color: var(--sb2) !important; background: var(--a-light); border-radius: 999px; padding: 2px 7px; }
.sbx-label { display:flex; align-items:center; gap: 8px; font-size: 0.66rem; font-weight: 700; letter-spacing: .12em;
  text-transform: uppercase; color: var(--sb-faint) !important; margin: 4px 0 10px 4px; }
.sbx-label::after { content:""; flex: 1; height: 1px; background: linear-gradient(90deg, rgba(var(--a-text-rgb),0.25), transparent); }

/* nav items with icons */
[data-testid="stSidebar"] [data-testid="stRadioOption"] { position: relative; padding: 11px 12px 11px 50px !important;
  border-radius: 12px !important; transition: all .2s ease !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]::after {
  content: ""; position: absolute; left: 14px; top: 50%; width: 18px; height: 18px; transform: translateY(-50%);
  background: var(--sb-icon); -webkit-mask-size: contain; mask-size: contain; -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat;
  transition: background .2s ease; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover { background: rgba(255,255,255,0.07) !important; transform: translateX(3px); }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover::after { background: var(--a-lighter); }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
  background: linear-gradient(90deg, rgba(var(--a-rgb),0.35), rgba(var(--a-strong-rgb),0.25)) !important;
  border: 1px solid rgba(var(--a-light-rgb),0.55) !important;
  box-shadow: 0 8px 24px rgba(0,0,0,0.30), 0 0 22px rgba(var(--a-rgb),0.25), inset 0 1px 0 rgba(255,255,255,0.10) !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"]::after { background: #FFFFFF; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"]::before { left: -1px; top: 10px; bottom: 10px; }

/* model health card */
.sbx-card { position: relative; overflow: hidden; border-radius: 16px; padding: 14px; margin-top: 18px;
  background: linear-gradient(160deg, rgba(0,0,0,0.30), rgba(0,0,0,0.12)); border: 1px solid rgba(var(--a-text-rgb),0.16); }
.sbx-health { display:flex; align-items:center; gap: 14px; }
.sbx-ring { position: relative; width: 64px; height: 64px; flex-shrink: 0; }
.sbx-ring b { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; font-size: 0.82rem; font-weight: 800; }
.sbx-ring svg circle:last-of-type { animation: drawRing 1.4s cubic-bezier(.2,.8,.2,1) both; filter: drop-shadow(0 0 5px rgba(var(--a-rgb),0.7)); }
.sbx-h-title { font-size: 0.86rem; font-weight: 700; }
.sbx-h-sub { font-size: 0.72rem; color: var(--sb-muted) !important; margin-top: 3px; line-height: 1.4; }
.sbx-online { display:inline-flex; align-items:center; gap: 6px; font-size: 0.68rem; font-weight: 700; color: var(--a-light) !important;
  background: rgba(var(--a-rgb),0.14); border: 1px solid rgba(var(--a-rgb),0.35); border-radius: 999px; padding: 2px 8px; margin-top: 6px; }
.sbx-tiles { display:grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 12px; }
.sbx-tile { border-radius: 11px; padding: 9px 10px; background: rgba(255,255,255,0.05); border: 1px solid rgba(var(--a-text-rgb),0.12);
  transition: transform .2s ease, border-color .2s ease; }
.sbx-tile:hover { transform: translateY(-2px); border-color: rgba(var(--a-light-rgb),0.45); }
.sbx-tile .v { font-size: 1.05rem; font-weight: 800; letter-spacing: -0.02em; }
.sbx-tile .k { font-size: 0.64rem; color: var(--sb-muted) !important; text-transform: uppercase; letter-spacing: .07em; margin-top: 1px; }

/* tip card */
.sbx-tip { position: relative; border-radius: 16px; padding: 14px 14px 14px 14px; margin-top: 14px; overflow: hidden;
  background: linear-gradient(135deg, rgba(var(--g-rgb),0.22), rgba(var(--g-rgb),0.06)); border: 1px solid rgba(var(--g-rgb),0.40); }
.sbx-tip::after { content:""; position:absolute; right:-30px; top:-30px; width: 90px; height: 90px; border-radius: 50%;
  background: radial-gradient(circle, rgba(var(--g-light-rgb),0.35), transparent 70%); }
.sbx-tip-h { display:flex; align-items:center; gap: 7px; font-size: 0.68rem; font-weight: 800; letter-spacing: .1em;
  text-transform: uppercase; color: var(--g-light) !important; }
.sbx-tip p { margin: 7px 0 0 0 !important; font-size: 0.8rem !important; line-height: 1.5; color: var(--g-text) !important; }

.sbx-foot { display:flex; align-items:center; gap: 10px; margin-top: 16px; padding: 10px 12px; border-radius: 12px;
  background: rgba(0,0,0,0.20); border: 1px solid rgba(var(--a-text-rgb),0.10); }
.sbx-avatar { width: 30px; height: 30px; border-radius: 9px; flex-shrink: 0; display:flex; align-items:center; justify-content:center;
  background: linear-gradient(145deg, var(--g), var(--g-dark)); font-size: 0.72rem; font-weight: 800; color: var(--on-g) !important; }
.sbx-foot .t { font-size: 0.74rem; font-weight: 700; }
.sbx-foot .s { font-size: 0.64rem; color: var(--sb-faint) !important; margin-top: 1px; }
"""


def mini_ring(value, size=64, stroke=7):
    r = (size - stroke) / 2
    c = 2 * np.pi * r
    return (f'<div class="sbx-ring"><svg width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
            f'<circle cx="{size/2}" cy="{size/2}" r="{r}" fill="none" stroke="rgba(255,255,255,0.10)" stroke-width="{stroke}"/>'
            f'<circle cx="{size/2}" cy="{size/2}" r="{r}" fill="none" stroke="{T["a"]}" stroke-width="{stroke}" '
            f'stroke-linecap="round" stroke-dasharray="{c * value:.1f} {c:.1f}" transform="rotate(-90 {size/2} {size/2})"/>'
            f'<defs><linearGradient id="sbxg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{T["a_light"]}"/>'
            f'<stop offset="1" stop-color="{T["g"]}"/></linearGradient></defs></svg><b>{value:.0%}</b></div>')


html(f"<style>{SIDEBAR_CSS}\n{_nav_icon_css()}</style>")

FLAT_CSS = """
/* =================== FLAT / SOLID MODE ===================
   No glow, no gradients, no glass, no animations — solid dark colours only. */
.banner, .banner-art, [class*="st-key-card_"], .stat, .pbar-fill, .ring svg circle, .sbx-ring svg circle,
.sbx-logo, .sb-dot, .empty-icon, [data-testid="stChatMessage"], .step, .sbx-tile {
  animation: none !important;
}
.stApp { background: var(--bg) !important; }
[data-testid="stSidebar"] { background: var(--sb2) !important; border-right: 1px solid var(--border-soft) !important; }
[data-testid="stSidebar"]::before, .banner::before, .banner::after, .sbx-tip::after,
.pbar-fill::after, .stat::before { display: none !important; content: none !important; }

/* header: plain solid block */
.banner { background: var(--card) !important; border: 1px solid var(--border-soft) !important;
          border-left: 4px solid var(--a-mid) !important; box-shadow: none !important; border-radius: 12px !important; }
.banner .page-title { background: none !important; -webkit-background-clip: initial !important; background-clip: initial !important;
                      color: var(--text) !important; }
.banner .page-sub { color: var(--muted) !important; }
.banner .page-eyebrow { color: var(--a-mid) !important; }
.banner .page-eyebrow::before { background: var(--a-mid) !important; }
.banner-art { background: var(--sunk) !important; border: 1px solid var(--border-soft) !important; box-shadow: none !important;
              backdrop-filter: none !important; width: 64px !important; height: 64px !important; border-radius: 14px !important; }
.banner .page-badge { background: var(--sunk) !important; border-color: var(--border) !important; color: var(--muted) !important; }

/* cards: solid, no blur, no glow */
[class*="st-key-card_"], [class*="st-key-card_result"] {
  background: var(--card) !important; backdrop-filter: none !important; -webkit-backdrop-filter: none !important;
  border: 1px solid var(--border-soft) !important; box-shadow: none !important; border-radius: 12px !important;
}
[class*="st-key-card_"]:hover { box-shadow: none !important; border-color: var(--border) !important; }
.card-icon, .empty-icon { background: var(--sunk) !important; border: 1px solid var(--border-soft) !important; box-shadow: none !important; }
.card-step { background: transparent !important; border: 1px solid var(--border) !important; color: var(--faint) !important; }

/* result */
.hero-title { text-shadow: none !important; }
.ring, .ring svg circle, .sbx-ring svg circle { filter: none !important; }
.stat { background: var(--sunk) !important; }
.stat:hover, .step:hover, .sbx-tile:hover { transform: none !important; }
.stat .v { background: none !important; -webkit-background-clip: initial !important; background-clip: initial !important; color: var(--text) !important; }
.pbar-track { background: var(--sunk) !important; height: 8px !important; }
.pbar-fill { box-shadow: none !important; }
.badge.ok { background: var(--sunk) !important; border-color: var(--a-mid) !important; color: var(--a-text) !important; }

/* buttons: solid */
.stButton > button, [data-testid="stDownloadButton"] button { box-shadow: none !important; transform: none !important; }
.stButton > button[kind="primary"], [data-testid="stDownloadButton"] button,
[data-testid="stFileUploaderDropzone"] button {
  background: var(--btn) !important; border: 1px solid var(--btn) !important; color: var(--btn-text) !important; font-weight: 700 !important; }
.stButton > button[kind="primary"] p, [data-testid="stDownloadButton"] button p,
[data-testid="stFileUploaderDropzone"] button * { color: var(--btn-text) !important; }
.stButton > button[kind="primary"]:hover, [data-testid="stDownloadButton"] button:hover,
[data-testid="stFileUploaderDropzone"] button:hover { background: var(--btn-hover) !important; border-color: var(--btn-hover) !important; }
.stButton > button, .stButton > button:focus, .stButton > button:focus-visible, .stButton > button:active,
[data-testid="stDownloadButton"] button:focus { box-shadow: none !important; outline: none !important; }
[data-testid="stFileChip"] button svg, [data-testid="stFileUploaderFile"] button svg { color: var(--muted) !important; fill: var(--muted) !important; }
.stButton > button[kind="primary"]:disabled { background: var(--raised) !important; border-color: var(--border) !important; }
.stButton > button[kind="primary"]:disabled p { color: var(--faint) !important; }

/* tabs: simple underline */
[data-baseweb="tab-list"] { background: transparent !important; padding: 0 !important; border: none !important;
                            border-bottom: 1px solid var(--border-soft) !important; border-radius: 0 !important; }
[data-baseweb="tab"][aria-selected="true"] { background: transparent !important; }
[data-baseweb="tab"][aria-selected="true"] p { color: var(--text) !important; }

/* images */
[data-testid="stImage"] img { box-shadow: none !important; }
[data-testid="stImage"] img:hover { transform: none !important; }

/* chat */
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) { background: var(--raised) !important;
  border: 1px solid var(--border) !important; border-right: 3px solid var(--a) !important; }
[data-testid="stChatMessageAvatarCustom"] { background: var(--sunk) !important; }

/* sidebar: solid blocks */
.sbx-brand { background: rgba(0,0,0,0.18) !important; border: 1px solid rgba(255,255,255,0.08) !important; box-shadow: none !important; }
.sbx-logo { background: var(--btn) !important; box-shadow: none !important; border: none !important; }
.sbx-logo svg { stroke: var(--btn-text) !important; }
[data-testid="stTab"][aria-selected="true"] p { color: var(--a) !important; }
[data-testid="stFileUploaderFile"] button, [data-testid="stFileChip"] button { background: var(--raised) !important; border-color: var(--border) !important; }
.sbx-name { background: none !important; -webkit-background-clip: initial !important; background-clip: initial !important; color: #FFFFFF !important; }
.sbx-ver { background: rgba(255,255,255,0.10) !important; color: var(--sb-text) !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover { transform: none !important; background: rgba(255,255,255,0.05) !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
  background: rgba(0,0,0,0.28) !important; border: 1px solid rgba(255,255,255,0.10) !important; box-shadow: none !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"]::before { background: var(--a) !important; box-shadow: none !important; }
.sbx-card, .sbx-foot { background: rgba(0,0,0,0.18) !important; border: 1px solid rgba(255,255,255,0.07) !important; }
.sbx-tile { background: rgba(0,0,0,0.15) !important; border: 1px solid rgba(255,255,255,0.06) !important; }
.sbx-online { background: transparent !important; }
.sbx-tip { background: rgba(0,0,0,0.18) !important; border: 1px solid rgba(255,255,255,0.07) !important;
           border-left: 3px solid var(--g) !important; }
.sbx-avatar { background: var(--g-dark) !important; color: #FFFFFF !important; }

/* ---------- sidebar stays still: no scrolling inside it ---------- */
[data-testid="stSidebarContent"] { overflow: hidden !important; }

[data-testid="stSidebarUserContent"] { padding-bottom: 0.5rem !important; }
/* no scrollbar inside the sidebar */
[data-testid="stSidebar"] ::-webkit-scrollbar { width: 0 !important; height: 0 !important; }
[data-testid="stSidebar"] * { scrollbar-width: none !important; }
[data-testid="stSidebarResizeHandle"], [data-testid="stSidebar"] + div[style*="cursor"] { display: none !important; }
/* short screens: drop the extra cards so everything fits without scrolling */
@media (max-height: 1000px) { .sbx-foot { display: none !important; } }
@media (max-height: 860px) { .sbx-tip { display: none !important; } }
@media (max-height: 760px) { .sbx-tiles { display: none !important; } }

/* ---------- phones: sidebar opens and closes ---------- */
@media (max-width: 768px) {
  [data-testid="stSidebarContent"] { overflow-y: auto !important; }
  [data-testid="stSidebarCollapseButton"] { display: flex !important; visibility: visible !important; opacity: 1 !important; }
  [data-testid="stSidebarCollapseButton"] button { background: var(--a-deep) !important; border-radius: 9px !important; }
  [data-testid="stSidebarCollapseButton"] svg { color: #FFFFFF !important; fill: #FFFFFF !important; }
  /* fixed overlay with one fixed width, so it is either fully open or fully hidden (never stuck half-way) */
  [data-testid="stSidebar"] { position: fixed !important; top: 0 !important; left: 0 !important; height: 100dvh !important;
    width: min(85vw, 320px) !important; min-width: 0 !important; max-width: none !important; z-index: 999991 !important; }
  [data-testid="stSidebar"][data-collapsed="true"] { transform: translateX(-105%) !important; }
  [data-testid="stSidebar"][data-collapsed="false"] { transform: none !important; box-shadow: 8px 0 30px rgba(0,0,0,0.45) !important; }
  [data-testid="stSidebarContent"] { height: 100dvh !important; }
  .sbx-tip, .sbx-foot { display: none !important; }
}
"""
html(f"<style>{FLAT_CSS}</style>")

# Light golden sidebar: soft champagne background, dark-brown text, open/close button always visible.
GOLD_CSS = """
[data-testid="stSidebar"] { background: #EAD49F !important; border-right: 1px solid #D6BC7E !important; }
[data-testid="stSidebar"] * { color: #3A2A10; }
[data-testid="stSidebarHeader"] { padding: 10px 12px 0 12px !important; height: auto !important; min-height: 0 !important;
  display: flex !important; justify-content: flex-end !important; }
[data-testid="stSidebarUserContent"] { padding-top: 0.4rem !important; }

/* open / close buttons */
[data-testid="stSidebarCollapseButton"] { display: flex !important; visibility: visible !important; opacity: 1 !important; }
[data-testid="stSidebarCollapseButton"] button { background: #DFC487 !important; border-radius: 9px !important;
  width: 34px !important; height: 34px !important; border: 1px solid #CFB16C !important; }
[data-testid="stSidebarCollapseButton"] button:hover { background: #D6B972 !important; }
[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarCollapseButton"] button * { color: #5A4214 !important; }
[data-testid="stSidebarCollapseButton"] svg, [data-testid="stSidebarHeader"] svg { color: #5A4214 !important; fill: #5A4214 !important; }
[data-testid="stExpandSidebarButton"] { display: flex !important; visibility: visible !important; opacity: 1 !important;
  background: #EAD49F !important; border-radius: 9px !important; width: 36px !important; height: 36px !important;
  align-items: center !important; justify-content: center !important; }
[data-testid="stExpandSidebarButton"], [data-testid="stExpandSidebarButton"] * { color: #5A4214 !important; }
[data-testid="stExpandSidebarButton"] svg { color: #5A4214 !important; fill: #5A4214 !important; }

/* brand */
.sbx-brand { background: rgba(255,255,255,0.50) !important; border: 1px solid #D9BF82 !important; }
.sbx-logo { background: #C9952E !important; }
.sbx-logo svg { stroke: #FFFFFF !important; }
.sbx-name { color: #2E2009 !important; }
.sbx-tag { color: #8A6A2E !important; }
.sbx-ver { background: #DFC487 !important; color: #5A4214 !important; }
.sbx-label { color: #9A7A3A !important; }
.sbx-label::after { background: #D6BC7E !important; }

/* navigation */
[data-testid="stSidebar"] [data-testid="stRadioOption"] p { color: #4A3610 !important; font-weight: 500 !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]::after { background: #8A6A2E !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover { background: rgba(255,255,255,0.45) !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
  background: #FFFFFF !important; border: 1px solid #D9BF82 !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p { color: #2E2009 !important; font-weight: 600 !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"]::after { background: #C9952E !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"]::before { background: #C9952E !important; }

/* model health card */
.sbx-card, .sbx-foot, .sbx-tip { background: rgba(255,255,255,0.45) !important; border: 1px solid #D9BF82 !important; }
.sbx-tip { border-left: 3px solid #C9952E !important; }
.sbx-tip-h svg { stroke: #C9952E !important; }
.sbx-tip-h { color: #8A6A2E !important; }
.sbx-tip p, .sbx-foot .t, .sbx-h-title, .sbx-tile .v { color: #2E2009 !important; }
.sbx-tile { background: rgba(255,255,255,0.55) !important; border: 1px solid #DDC690 !important; }
.sbx-tile .k, .sbx-h-sub, .sbx-foot .s { color: #8A6A2E !important; }
.sbx-ring b { color: #2E2009 !important; }
.sbx-ring svg circle:first-of-type { stroke: #DFC487 !important; }
.sbx-ring svg circle:last-of-type { stroke: #C9952E !important; }
.sbx-online { color: #5A4214 !important; border: 1px solid #CFB16C !important; background: transparent !important; }
.sbx-online .sb-dot { background: #4CAF50 !important; box-shadow: none !important; }
.sbx-avatar { background: #C9952E !important; color: #FFFFFF !important; }
"""
html(f"<style>{GOLD_CSS}</style>")

# Slim top bar on phones: brand name next to the open button, no big empty gap.
HEADER_CSS = """
@media (max-width: 768px) {
  [data-testid="stHeader"] { background: var(--card) !important; height: 56px !important;
    border-bottom: 2px solid #EAD49F !important; }
  [data-testid="stHeader"]::after { content: "SkinAI"; position: absolute; left: 62px; top: 50%; transform: translateY(-50%);
    font-weight: 800; font-size: 1.15rem; letter-spacing: -0.02em; color: #EAD49F; pointer-events: none; }
  [data-testid="stExpandSidebarButton"] { width: 34px !important; height: 34px !important; }
  .block-container, [data-testid="stMainBlockContainer"] { padding-top: 0.2rem !important; }
}
"""
html(f"<style>{HEADER_CSS}</style>")

# Light gold touches on the main cards, and no grey "fade" while the app reruns.
MAIN_GOLD_CSS = """
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: var(--bg) !important; }
[data-stale="true"], [data-testid="stElementContainer"][data-stale="true"], .stale-element { opacity: 1 !important; filter: none !important; transition: none !important; }
[data-testid="stAppViewBlockContainer"], [data-testid="stMainBlockContainer"] { opacity: 1 !important; filter: none !important; }

[class*="st-key-card_"] { border: 1px solid rgba(234,212,159,0.22) !important; border-top: 2px solid #D9BF82 !important; }
.card-icon, .empty-icon { background: rgba(234,212,159,0.12) !important; border: 1px solid rgba(234,212,159,0.35) !important; }
.card-icon svg, .empty-icon svg { stroke: #EAD49F !important; }
.card-step { color: #EAD49F !important; border: 1px solid rgba(234,212,159,0.40) !important; background: rgba(234,212,159,0.06) !important; }
.card-title .sub { color: #CDB98F !important; }
.step { background: rgba(234,212,159,0.05) !important; border: 1px solid rgba(234,212,159,0.22) !important; }
.step .n { background: #EAD49F !important; border-color: #EAD49F !important; color: #2E2009 !important; }
.banner { border-color: rgba(234,212,159,0.22) !important; border-left: 4px solid #D9BF82 !important; }
.banner .page-eyebrow { color: #EAD49F !important; }
.banner .page-eyebrow::before { background: #EAD49F !important; }
[data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"], [data-baseweb="select"] > div {
  border-color: rgba(234,212,159,0.28) !important; }
"""
html(f"<style>{MAIN_GOLD_CSS}</style>")

with st.sidebar:
    html(f'<div class="sbx-brand"><span class="sbx-ver">{VERSION.upper()}</span>'
         f'<div class="sbx-logo">{icon("logo", 24, "#FFFFFF", 2)}</div>'
         f'<div><div class="sbx-name">SkinAI</div><div class="sbx-tag">AI Dermatology Assistant</div></div></div>')
    html('<div class="sbx-label">Workspace</div>')
    page = st.radio("Navigate", NAV, key="page", label_visibility="collapsed")

    history_df = records.load_history()
    saved_count = len(history_df)
    patient_count = history_df["patient"].nunique() if saved_count else 0
    tip = SKIN_TIPS[datetime.now().timetuple().tm_yday % len(SKIN_TIPS)]
    html(f"""
    <div class="sbx-label" style="margin-top:20px;">Model health</div>
    <div class="sbx-card">
        <div class="sbx-health">
            {mini_ring(TEST_METRICS['accuracy'])}
            <div>
                <div class="sbx-h-title">MobileNetV2</div>
                <div class="sbx-h-sub">Test accuracy on unseen images</div>
                <span class="sbx-online"><span class="sb-dot" style="margin:0;"></span>Online</span>
            </div>
        </div>
        <div class="sbx-tiles">
            <div class="sbx-tile"><div class="v">{len(class_names)}</div><div class="k">Classes</div></div>
            <div class="sbx-tile"><div class="v">3.9K</div><div class="k">Train images</div></div>
            <div class="sbx-tile"><div class="v">{saved_count}</div><div class="k">Saved scans</div></div>
            <div class="sbx-tile"><div class="v">{patient_count}</div><div class="k">Patients</div></div>
        </div>
    </div>
    <div class="sbx-tip">
        <div class="sbx-tip-h">{icon("activity", 13, T["g_light"], 2.4)} Skin tip of the day</div>
        <p>{tip}</p>
    </div>
    <div class="sbx-foot">
        <div class="sbx-avatar">AI</div>
        <div><div class="t">University AI Project</div><div class="s">Educational prototype · not a medical device</div></div>
    </div>
    """)


# =====================================================================
# PAGE 1 — ANALYZE
# =====================================================================
@st.cache_data(show_spinner=False)
def ga_results():
    """Genetic algorithm + hill climbing + brute force pick the best short questionnaire (week 5)."""
    return optimizer.run_all()


def analyze_image(img):
    """Run every AI step once and keep the results (so other buttons don't erase them)."""
    batch = ae.preprocess(img)
    single, tta = ae.predict_tta(model, img)                     # Test-Time Augmentation
    uncertainty = ae.mc_dropout_uncertainty(model, batch)        # Monte Carlo Dropout
    image_top = int(np.argmax(tta))
    try:
        overlay = ae.heatmap_overlay(img, ae.grad_cam(model, batch, image_top))   # Grad-CAM
    except Exception:
        overlay = None          # never let the heatmap break the main prediction
    skin = ae.detect_skin(img)                                   # out-of-distribution check
    return {
        "scan_id": records.new_scan_id(),
        "time": datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "single_probs": single, "tta_probs": tta, "image_top": image_top,
        "uncertainty": uncertainty, "overlay": overlay, "skin": skin,
        "area": ae.affected_area(img, skin["mask"], highlight=tuple(int(x) for x in _rgb(T["a"]).split(","))),             # K-Means
        "quality": ae.image_quality(img),
    }


def empty_state():
    with card("empty"):
        features = ["Test-Time Augmentation", "Monte Carlo uncertainty", "Grad-CAM explanation",
                    "K-Means affected area", "Bayesian symptom fusion", "PDF report & records"]
        feats = "".join(f'<div class="feature">{icon("check", 14, GREEN_BRIGHT, 2.4)}{f}</div>' for f in features)
        html(f"""
        <div class="empty">
            <div class="empty-icon">{icon("scan", 28, GREEN_ACCENT, 1.7)}</div>
            <h3>No analysis yet</h3>
            <p>Add the patient's details, upload or capture a clear close-up of the skin, then run the analysis.
            Results and the visual explanation will appear here.</p>
            <div class="steps">
                <div class="step"><div class="n">1</div><div class="t">Patient</div><div class="d">Name, age and gender</div></div>
                <div class="step"><div class="n">2</div><div class="t">Image</div><div class="d">Upload or use the camera</div></div>
                <div class="step"><div class="n">3</div><div class="t">Symptoms</div><div class="d">Optional questionnaire</div></div>
                <div class="step"><div class="n">4</div><div class="t">Analyze</div><div class="d">AI result in seconds</div></div>
            </div>
            <div class="feature-list">{feats}</div>
        </div>
        """)


def page_analyze():
    page_header("Diagnostics", "Skin Analysis",
                "Classify a skin image as Acne, Eczema or Psoriasis — with explanation, uncertainty and guidance.",
                f'{icon("shield", 13, GREEN_TEXT, 2.2)} Educational use only')

    left, right = st.columns([5, 7], gap="large")

    # ------------------------------------------------------------- inputs
    with left:
        with card("patient"):
            card_title("user", "Patient", "Shown on the report and saved records", "STEP 1")
            st.text_input("Full name", key="p_name", placeholder="e.g. Ali Khan")
            c1, c2 = st.columns(2)
            with c1:
                st.number_input("Age", min_value=0, max_value=120, value=None, step=1, key="p_age", placeholder="Years")
            with c2:
                st.selectbox("Gender", ["Not specified", "Female", "Male", "Other"], key="p_gender")
        patient = {
            "name": st.session_state.get("p_name", "").strip(),
            "age": st.session_state.get("p_age"),
            "gender": "" if st.session_state.get("p_gender") in (None, "Not specified") else st.session_state.get("p_gender"),
        }

        image, raw_bytes = None, None
        with card("image"):
            card_title("image", "Skin image", "JPG, PNG or WEBP · clear close-up in good light", "STEP 2")
            tab_upload, tab_camera = st.tabs(["Upload file", "Use camera"])
            with tab_upload:
                uploaded = st.file_uploader("Upload skin image", type=["jpg", "jpeg", "png", "webp"],
                                            label_visibility="collapsed")
                if uploaded is not None:
                    raw_bytes, image = uploaded.getvalue(), Image.open(uploaded)
            with tab_camera:
                photo = st.camera_input("Take a photo", label_visibility="collapsed")
                if photo is not None:
                    raw_bytes, image = photo.getvalue(), Image.open(photo)
            if image is not None:
                p1, p2 = st.columns([3, 2])
                with p1:
                    st.image(image, width="stretch")
                with p2:
                    w, h = image.size
                    html(f'<div class="note" style="margin-top:0;"><b style="color:var(--text);">Preview</b><br>'
                         f'Original: {w} × {h}px<br>Model input: 224 × 224px<br>'
                         f'Source: {"camera" if photo is not None and uploaded is None else "upload"}</div>')

        with card("symptoms"):
            card_title("clip", "Symptoms", "Optional · combined with the image using Bayes' rule", "STEP 3")
            ga = ga_results()
            picked = [k for k, bit in zip(ga["keys"], ga["ga"]["mask"]) if bit]
            with st.expander("Answer symptom questions"):
                html(f'<div class="note" style="margin-top:0;">★ = chosen by a genetic algorithm as the {len(picked)} most '
                     f'useful questions ({ga["ga"]["acc"]:.0%} accuracy on simulated patients). The rest are optional.</div>')
                order = picked + [k for k in ae.SYMPTOM_QUESTIONS if k not in picked]
                for key in order:
                    q = ae.SYMPTOM_QUESTIONS[key]
                    label = ("★ " if key in picked else "") + q["question"]
                    st.selectbox(label, [ae.NOT_SURE] + list(q["likelihood"].keys()), key=f"sym_{key}")

        analyze = st.button("Analyze skin image", type="primary", width="stretch", disabled=image is None)

    # ------------------------------------------------------------- state
    if image is None:
        st.session_state.result = None
    else:
        image_id = hashlib.md5(raw_bytes).hexdigest()
        if st.session_state.get("image_id") != image_id:      # new image -> clear old result
            st.session_state.image_id = image_id
            st.session_state.result = None
        if analyze:
            with right:
                with st.spinner("Running analysis — 5-view prediction, uncertainty, Grad-CAM, K-Means..."):
                    st.session_state.result = analyze_image(image)

    # ------------------------------------------------------------- results
    with right:
        res = st.session_state.get("result")
        if image is None or not res:
            if image is not None:
                html(f'<div class="notice">{icon("activity", 17, TAN)}<div>Image ready. Press '
                     f'<b>Analyze skin image</b> to run the AI.</div></div>')
            empty_state()
            return
        render_results(res, image, patient)


def render_results(res, image, patient):
    # combine with symptoms (recomputed live, so answers can change after analysis)
    answers = {k: st.session_state.get(f"sym_{k}", ae.NOT_SURE) for k in ae.SYMPTOM_QUESTIONS}
    fused, used = ae.bayesian_fusion(res["tta_probs"], class_names, answers)
    final = fused if used else res["tta_probs"]
    top = int(np.argmax(final))
    confidence = float(final[top])
    uncertain = confidence < LOW_CONFIDENCE
    res.update({
        "fused_probs": fused, "symptoms_used": used, "final_probs": final,
        "top": top, "confidence": confidence, "uncertain": uncertain,
        "result_label": (f"Uncertain (closest match: {class_names[top]})" if uncertain else class_names[top]),
    })
    st.session_state.chat_context = {
        "condition": class_names[top], "confidence": confidence, "uncertain": uncertain,
        "certainty_level": res["uncertainty"]["level"], "area": res["area"]["percent"],
    }
    # knowledge base: facts from this scan -> forward chaining (week 8)
    facts = kb.facts_from_scan(class_names[top], confidence, res["uncertainty"]["level"],
                               res["area"]["percent"], answers, res["quality"]["sharp_ok"])
    known, fired = kb.forward_chain(facts)
    st.session_state.reasoning = {"facts": sorted(facts), "known": known, "fired": fired,
                                  "label": res["result_label"]}

    # out-of-distribution check
    if not res["skin"]["is_skin"]:
        html(f'<div class="notice">{icon("alert", 17, TAN)}<div><b>This doesn\'t look like a skin photo.</b> '
             f'Only {res["skin"]["percent"]:.0f}% of the pixels have skin-like colour, so the model would only be '
             f'guessing. Please upload a clear close-up of the skin.</div></div>')
        if not st.checkbox("Show the result anyway"):
            return

    u, q = res["uncertainty"], res["quality"]
    text_c, soft_c, bar_c = CLASS_COLORS[top % len(CLASS_COLORS)]

    # ---- hero result ----
    with card("result"):
        title = "Uncertain" if uncertain else class_names[top]
        sub = (f"Closest match: {class_names[top]} · below the {LOW_CONFIDENCE:.0%} confidence limit"
               if uncertain else "Most likely condition")
        basis = "Image + symptoms (Bayesian)" if used else "Image only · 5-view average"
        cert_kind = {"High": "ok", "Medium": "", "Low": "warn"}[u["level"]]
        badges = (badge(f'{icon("brain", 12, GREEN_TEXT if cert_kind == "ok" else TAN if cert_kind == "warn" else MUTED, 2.2)}'
                        f'{u["level"]} certainty', cert_kind)
                  + badge(basis)
                  + badge("Sharp image" if q["sharp_ok"] else "Blurry image", "" if q["sharp_ok"] else "warn")
                  + badge(q["light_label"], "" if q["light_ok"] else "warn"))
        html(f"""
        <div class="hero">
            <div>
                <div class="eyebrow">AI assessment · {res['time']}</div>
                <div class="hero-title" style="color:{TAN if uncertain else text_c};">{title}</div>
                <div class="hero-sub">{sub}</div>
                <div class="badges">{badges}</div>
            </div>
            {ring(confidence, TAN if uncertain else bar_c)}
        </div>
        """)
        html('<div style="height:16px;"></div>')
        stats([
            ("Certainty", f"{u['certainty']:.0%}", f"MC Dropout × {u['runs']}"),
            ("Affected area", f"{res['area']['percent']:.1f}%", "K-Means estimate"),
            ("Skin pixels", f"{res['skin']['percent']:.0f}%", "YCbCr skin check"),
            ("Views", "5", "Test-Time Augmentation"),
        ])
        if uncertain:
            html(f'<div class="notice warn">{icon("alert", 17, TAN)}<div>No single condition is reported. The image '
                 f'may be unclear, or it may not show Acne, Eczema or Psoriasis — a dermatologist should review it.</div></div>')

    # ---- probabilities ----
    with card("probs"):
        card_title("activity", "Class probabilities", "Final score for each condition")
        prob_bars(final, class_names)

    # ---- explainable AI ----
    with card("xai"):
        card_title("eye", "Visual explanation", "What the model looked at, and the region it found")
        i1, i2, i3 = st.columns(3)
        with i1:
            st.image(ae.to_model_size(image), caption="Input (224 × 224)", width="stretch")
        with i2:
            if res["overlay"] is not None:
                st.image(res["overlay"], caption=f"Grad-CAM · {class_names[res['image_top']]}", width="stretch")
            else:
                st.caption("Heatmap not available for this image.")
        with i3:
            st.image(res["area"]["overlay"], caption="Affected area · K-Means", width="stretch")
        html('<div class="note">Grad-CAM: red/yellow regions influenced the decision most, blue regions barely mattered. '
             'Highlighted overlay: pixels K-Means grouped as the most inflamed region.</div>')

        with st.expander("How the AI reached this result"):
            rows = "".join(
                f"<tr><td>{name}</td><td class='num'>{res['single_probs'][i]:.1%}</td><td class='num'>{res['tta_probs'][i]:.1%}</td>"
                f"<td class='num'>±{u['std'][i]:.1%}</td><td class='num'>{(f'{fused[i]:.1%}' if used else '—')}</td></tr>"
                for i, name in enumerate(class_names))
            html(f"""
            <table class="tbl">
                <tr><th>Class</th><th>Single view</th><th>TTA · 5 views</th><th>MC spread</th><th>+ Symptoms</th></tr>
                {rows}
            </table>
            <div class="note"><b>Single view</b>: one prediction. <b>TTA</b>: average over the photo flipped, rotated ±15°
            and zoomed. <b>MC spread</b>: variation across {u['runs']} Monte Carlo Dropout runs (smaller = surer).
            <b>+ Symptoms</b>: TTA result updated with the questionnaire using Bayes' rule ({used} answer{'s' if used != 1 else ''} used).</div>
            """)

    # ---- AI guide: rule-based expert system with forward chaining ----
    with card("guide"):
        r = st.session_state.reasoning
        advice = [kb.ADVICE_TEXT[f] for f in ["Advice(AcneCare)", "Advice(EczemaCare)", "Advice(AvoidScratching)",
                                               "Advice(RetakePhoto)", "SeeDermatologist"] if f in r["known"]]
        if not advice:
            advice = ["No warning signs were found. If the skin gets worse or does not improve, see a dermatologist."]
        tip, rest = guide_parts(class_names[top], confidence)
        if tip is not None and "SeeDermatologist" not in r["known"]:
            advice.append(f"See a doctor if {rest}")
        items = "".join(f"<li style='margin:0 0 4px 0;'>{a}</li>" for a in advice)
        fired = " → ".join(rule["id"] for rule in r["fired"]) or "none"
        html(f"""
        <div class="guide">
            <div class="card-icon">{icon("steth", 16)}</div>
            <div><h4 style="margin:0 0 4px 0;padding:0;font-size:0.98rem;font-weight:700;">AI Guide</h4>
            <ul style="margin:4px 0 0 18px;padding:0;font-size:0.9rem;line-height:1.55;">{items}</ul>
            <div class="note">Expert system · forward chaining fired {fired} · not a medical diagnosis.
            Open the Reasoning page to see the rules and the proof.</div></div>
        </div>
        """)

    # ---- record, report, feedback ----
    with card("actions"):
        card_title("file", "Record & report", f"Scan ID {res['scan_id']}")
        a1, a2 = st.columns(2)
        saved = res["scan_id"] in st.session_state.setdefault("saved_scans", set())
        with a1:
            if st.button("Saved to patient record" if saved else "Save to patient record",
                         width="stretch", disabled=saved, icon=":material/check:" if saved else ":material/save:"):
                records.save_scan(res["scan_id"], patient, image, res)
                st.session_state.saved_scans.add(res["scan_id"])
                st.rerun()
        with a2:
            pdf_bytes = records.build_pdf(res, patient, class_names, image,
                                          guide_text(class_names[top], confidence), TEST_METRICS["accuracy"])
            name_part = re.sub(r"[^A-Za-z0-9]+", "_", patient["name"]).strip("_") or "patient"
            st.download_button("Download PDF report", data=pdf_bytes, mime="application/pdf", icon=":material/download:",
                               file_name=f"SkinAI_report_{name_part}_{res['scan_id'][:12]}.pdf", width="stretch")
        if not patient["name"]:
            html('<div class="note">Tip: add the patient\'s name so the record and report show it.</div>')

        given = res["scan_id"] in st.session_state.setdefault("feedback_scans", set())
        with st.expander("Doctor feedback — was the AI right?"):
            if given:
                st.success("Feedback saved. The image is stored with the doctor's label for future retraining.")
            else:
                html('<div class="note" style="margin-top:0;">A doctor can confirm or correct the AI. Corrected images are '
                     'saved by label, ready to be added to the training data (human-in-the-loop learning).</div>')
                verdict = st.radio("The AI's answer was", ["Correct", "Wrong"], horizontal=True, key="fb_verdict")
                true_label = class_names[top]
                if verdict == "Wrong":
                    others = [c for c in class_names if c != class_names[top]] + ["Other condition", "Healthy skin"]
                    true_label = st.selectbox("Correct diagnosis", others, key="fb_label")
                notes = st.text_input("Notes (optional)", key="fb_notes")
                if st.button("Submit feedback", width="stretch"):
                    records.save_feedback(res["scan_id"], image, class_names[top], confidence,
                                          verdict == "Correct", true_label, notes)
                    st.session_state.feedback_scans.add(res["scan_id"])
                    st.rerun()


# =====================================================================
# PAGE 2 — ASSISTANT (offline NLP chatbot)
# =====================================================================
def page_chat():
    page_header("Assistant", "Ask SkinAI",
                "An offline assistant that answers questions about skin conditions, your result and the AI.",
                f'{icon("brain", 13, GREEN_TEXT, 2.2)} NLP · TF-IDF')

    ctx = st.session_state.get("chat_context")
    history = st.session_state.setdefault("chat_history", [])

    _, mid, _ = st.columns([1, 10, 1])
    with mid:
        # ---- context + quick questions in one compact card ----
        with card("chat_top"):
            if ctx:
                label = (f"Uncertain · closest {ctx['condition']}" if ctx["uncertain"]
                         else f"{ctx['condition']} · {ctx['confidence']:.0%}")
                html(f'<div class="ctx">{icon("check", 15, GREEN_BRIGHT, 2.4)}<div>Using your last scan: '
                     f'<b>{label}</b> — ask "how do I treat it?" and the assistant knows what "it" means.</div></div>')
            else:
                html(f'<div class="ctx">{icon("scan", 15, TAN, 2.2)}<div>No scan yet — analyze an image first to ask '
                     f'about your own result. General questions work anytime.</div></div>')
            html('<div class="sb-label" style="margin:14px 0 8px 2px;">Quick questions</div>')
            cols = st.columns(3)
            for n, q in enumerate(chatbot.SUGGESTED_QUESTIONS):
                with cols[n % 3]:
                    if st.button(q, key=f"sugg_{n}", width="stretch"):
                        st.session_state.pending_question = q

        def ask(question):
            reply = chatbot.answer(question, ctx)
            history.append({"role": "user", "text": question})
            history.append({"role": "assistant", "text": reply["answer"], "score": reply["score"],
                            "matched": reply["matched"], "ctx": reply["topic_from_context"],
                        "retrieved": reply.get("retrieved", [])})

        pending = st.session_state.pop("pending_question", None)
        if pending:
            ask(pending)

        # ---- conversation ----
        if not history:
            html(f"""
            <div class="empty" style="padding-top:28px;">
                <div class="empty-icon">{icon("chat", 28, GREEN_ACCENT, 1.7)}</div>
                <h3>How can I help?</h3>
                <p>Type a question below or tap a quick question. I understand English and some Roman Urdu
                — e.g. <i>"eczema mein kya avoid karun?"</i></p>
            </div>
            """)
        for msg in history:
            with st.chat_message(msg["role"], avatar=":material/person:" if msg["role"] == "user" else ":material/biotech:"):
                st.markdown(msg["text"])
                if msg["role"] == "assistant" and msg.get("matched"):
                    extra = " · used scan context" if msg.get("ctx") else ""
                    st.caption(f"Matched “{msg['matched']}” · similarity {msg['score']:.2f}{extra}")
                    if msg.get("retrieved"):
                        top3 = " · ".join(f"“{q}” {sc:.2f}" for q, sc in msg["retrieved"])
                        st.caption(f"Retrieved (top 3): {top3}")
        if history:
            c1, c2 = st.columns([1, 3])
            with c1:
                if st.button("Clear conversation", icon=":material/delete:"):
                    st.session_state.chat_history = []
                    st.rerun()
        typed = st.chat_input("Ask about acne, eczema, psoriasis, your result, or the AI...")
        if typed:
            ask(typed)
            st.rerun()
        with st.expander("How the assistant works"):
            html('<div class="note" style="margin-top:0;">1. Your question is cleaned — Roman Urdu mapped to English, '
                 'stop-words removed, words stemmed.<br>2. It becomes a TF-IDF vector.<br>3. Cosine similarity finds the '
                 'closest known question in the knowledge base.<br>4. Your last scan is used as context.<br>'
                 'Runs fully offline — no internet or API key needed.</div>')


# =====================================================================
# PAGE 3 — REASONING (knowledge representation, logic, search: weeks 3, 4, 8)
# =====================================================================
REL_COLORS = {"IS-A": "#F5A524", "HAS-SYMPTOM": "#A6A6AE", "AFFECTS": "#7D828C", "TREATED-BY": "#C9CDD6",
              "TRIGGERED-BY": "#73737B", "LINKED-TO": "#F87171", "PRESCRIBED-BY": "#C9CDD6",
              "GIVEN-BY": "#C9CDD6", "DIAGNOSED-BY": "#F5A524"}


def kg_dot(highlight=None):
    """Knowledge graph as Graphviz DOT; nodes on `highlight` (a path) are drawn in amber."""
    hl = set(highlight or [])
    hl_edges = set(zip(highlight or [], (highlight or [])[1:]))
    lines = ['digraph KG {', 'graph [bgcolor="transparent", rankdir=LR, pad=0.2, nodesep=0.25, ranksep=0.55];',
             f'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, color="{BORDER}", '
             f'fillcolor="{CARD_DARK}", fontcolor="{TEXT}"];',
             f'edge [fontname="Helvetica", fontsize=8, color="{FAINT}", fontcolor="{MUTED}", arrowsize=0.6];']
    for n in kb.nodes():
        if n in kb.CONDITIONS:
            lines.append(f'"{n}" [fillcolor="{CARD_RAISED}", color="{GREEN_BRIGHT}", penwidth=1.6];')
        if n in hl:
            lines.append(f'"{n}" [fillcolor="{GREEN_BRIGHT}", fontcolor="#111113", color="{GREEN_BRIGHT}"];')
    for s, r, o in kb.TRIPLES:
        on_path = (s, o) in hl_edges or (o, s) in hl_edges
        col = GREEN_BRIGHT if on_path else REL_COLORS.get(r, FAINT)
        width = 2.4 if on_path else 0.8
        lines.append(f'"{s}" -> "{o}" [label="{r}", color="{col}", penwidth={width}];')
    lines.append("}")
    return "\n".join(lines)


def page_reasoning():
    page_header("Reasoning", "Knowledge & Reasoning",
                "How SkinAI stores medical knowledge, reasons with rules and searches for explanations.",
                f'{icon("layers", 13, GREEN_TEXT, 2.2)} Logic · KR · Search')

    rel_count = len({r for _, r, _ in kb.TRIPLES})
    stats([
        ("Concepts", str(len(kb.nodes())), "nodes in the graph"),
        ("Facts", str(len(kb.TRIPLES)), "(subject, relation, object)"),
        ("Relations", str(rel_count), "IS-A, HAS-SYMPTOM ..."),
        ("Rules", str(len(kb.RULES)), "IF-THEN, FOL style"),
    ])
    html('<div style="height:16px;"></div>')

    # ---- search ----
    with card("rs_search"):
        card_title("scan", "Search the knowledge graph",
                   "BFS, DFS, UCS and A* find a path between two concepts · weeks 3–4")
        all_nodes = kb.nodes()
        c1, c2 = st.columns(2)
        with c1:
            start = st.selectbox("Start concept", all_nodes, index=all_nodes.index("Severe itching"), key="kg_start")
        with c2:
            goal = st.selectbox("Goal concept", all_nodes, index=all_nodes.index("Dermatologist"), key="kg_goal")
        rows = kb.compare_search(start, goal) if start != goal else []
        if not rows:
            html('<div class="note">Pick two different concepts.</div>')
        else:
            best = min(r["expanded"] for r in rows if r["path"])
            body = "".join(
                f"<tr><td><b>{r['algorithm']}</b></td><td>{r['structure']}</td>"
                f"<td class='num'>{r['hops']}</td><td class='num'>{r['cost']}</td>"
                f"<td class='num'>{r['expanded']}{' ★' if r['expanded'] == best else ''}</td>"
                f"<td>{' → '.join(r['path'])}</td></tr>" for r in rows)
            html(f'<table class="tbl" style="margin-top:6px;"><tr><th>Algorithm</th><th>Frontier</th><th>Hops</th>'
                 f'<th>Cost</th><th>Expanded</th><th>Path found</th></tr>{body}</table>')
            html('<div class="note">Edge costs: IS-A, HAS-SYMPTOM, AFFECTS 1 · TREATED-BY, TRIGGERED-BY, LINKED-TO 2. '
                 'BFS finds the fewest hops, UCS and A* the lowest cost, DFS just the first path it reaches. '
                 'A* uses h(n) = hops to the goal × 1 (the cheapest edge), which never overestimates, so it is '
                 'admissible and A* stays optimal while expanding fewer nodes. ★ = fewest nodes expanded.</div>')
            astar_path = next(r["path"] for r in rows if r["algorithm"] == "A*")
            with st.expander("Show the knowledge graph with the A* path highlighted"):
                st.graphviz_chart(kg_dot(astar_path), width="stretch")

    # ---- rules + chaining ----
    r = st.session_state.get("reasoning")
    c1, c2 = st.columns([6, 5], gap="medium")
    with c1:
        with card("rs_forward"):
            card_title("activity", "Forward chaining on your last scan", "Data-driven: facts → rules → new facts · week 8")
            if not r:
                html('<div class="note">Analyze an image first. The scan’s facts will be run through the rule base here.</div>')
            else:
                facts = "".join(f"<span class='badge' style='margin:0 6px 6px 0;'>{f}</span>" for f in r["facts"])
                html(f'<div class="note" style="margin-top:4px;">Starting facts from <b>{r["label"]}</b>:</div>'
                     f'<div style="margin-top:6px;">{facts}</div>')
                if r["fired"]:
                    steps = "".join(f"<tr><td class='num'>{i + 1}</td><td><b>{rule['id']}</b></td>"
                                    f"<td>{' ∧ '.join(rule['if'])} → <b>{rule['then']}</b></td></tr>"
                                    for i, rule in enumerate(r["fired"]))
                    html(f'<table class="tbl" style="margin-top:10px;"><tr><th>Step</th><th>Rule</th>'
                         f'<th>Fired</th></tr>{steps}</table>')
                else:
                    html('<div class="note">No rule fired for these facts.</div>')
    with c2:
        with card("rs_backward"):
            card_title("steth", "Backward chaining: see a doctor?", "Goal-driven proof, like a Prolog query · week 8")
            if not r:
                html('<div class="note">Analyze an image first.</div>')
            else:
                proved, trace = kb.backward_chain("SeeDermatologist", set(r["facts"]))
                verdict = ("Yes — a dermatologist visit is advised." if proved
                           else "Not required by the rules — but see a doctor if it worsens.")
                html(f'<div class="ctx" style="margin-top:4px;">{icon("check" if proved else "alert", 15, GREEN_BRIGHT if proved else TAN, 2.4)}'
                     f'<div><b>Goal: SeeDermatologist</b><div class="note" style="margin-top:2px;">{verdict}</div></div></div>')
                st.code("\n".join("  " * d + t for d, t in trace), language=None)

    with card("rs_rules"):
        card_title("clip", "Rule base", "First-order-logic style rules used by the AI Guide")
        body = "".join(f"<tr><td><b>{rule['id']}</b></td><td>{rule['fol']}</td></tr>" for rule in kb.RULES)
        html(f'<table class="tbl" style="margin-top:6px;"><tr><th>Rule</th><th>Logic</th></tr>{body}</table>')
        html('<div class="note">∀ = for all · ∧ = and · ¬ = not · → = implies. Modus ponens: from P and P → Q, conclude Q. '
             'Unknown facts count as false (closed-world assumption).</div>')

    with card("rs_semantic"):
        card_title("db", "Semantic network", "IS-A hierarchy with inheritance")
        body = ""
        for c in kb.CONDITIONS:
            chain = " → ".join([c] + kb.ancestors(c))
            inh = "; ".join(f"{r_} {o} (from {src})" for _, r_, o, src in kb.inherited_facts(c))
            body += f"<tr><td><b>{c}</b></td><td>{chain}</td><td>{inh}</td></tr>"
        html(f'<table class="tbl" style="margin-top:6px;"><tr><th>Condition</th><th>IS-A chain</th>'
             f'<th>Inherited facts</th></tr>{body}</table>')
        html('<div class="note">No condition stores “diagnosed by a dermatologist” itself: each inherits it from '
             '“Skin condition” through IS-A links. Facts are stored as triples, as in a knowledge graph.</div>')


# =====================================================================
# PAGE 4 — PATIENT RECORDS
# =====================================================================
def page_records():
    page_header("Records", "Patient Records",
                "Saved scans stored locally on this computer — history, progress and comparison.")

    df = records.load_history()
    if df.empty:
        with card("rec_empty"):
            html(f"""
            <div class="empty">
                <div class="empty-icon">{icon("db", 28, GREEN_ACCENT, 1.7)}</div>
                <h3>No saved scans yet</h3>
                <p>Analyze an image on the Analyze page and press <b>Save to patient record</b>.
                Saved scans will appear here.</p>
            </div>
            """)
        return

    df["patient"] = df["patient"].fillna("Unnamed").astype(str)
    patients = sorted(df["patient"].unique())
    mode = df["result"].mode()
    stats([
        ("Total scans", str(len(df)), "saved records"),
        ("Patients", str(len(patients)), "unique names"),
        ("Most common", str(mode.iloc[0]) if not mode.empty else "—", "result"),
        ("Avg. confidence", f"{df['confidence'].mean():.0f}%", "across scans"),
    ])
    html('<div style="height:16px;"></div>')

    with card("rec_table"):
        t1, t2 = st.columns([3, 2])
        with t1:
            card_title("db", "Scan history", "Latest first")
        with t2:
            who = st.selectbox("Patient", ["All patients"] + patients, label_visibility="collapsed")
        view = df if who == "All patients" else df[df["patient"] == who]
        show = view[["time", "patient", "age", "result", "confidence", "certainty", "area_percent"]].rename(columns={
            "time": "Date & time", "patient": "Patient", "age": "Age", "result": "Result",
            "confidence": "Confidence %", "certainty": "Certainty", "area_percent": "Affected area %"})
        show["Age"] = show["Age"].apply(lambda a: "—" if pd.isna(a) or a == "" else str(int(float(a))))
        st.dataframe(show.iloc[::-1], hide_index=True, width="stretch")
        d1, d2 = st.columns([1, 1])
        with d1:
            st.download_button("Export CSV", data=view.to_csv(index=False).encode("utf-8"), icon=":material/download:",
                               file_name="skinai_patient_records.csv", mime="text/csv")
        with d2:
            with st.popover("Delete all records", icon=":material/delete:"):
                st.caption("This permanently deletes every saved scan on this computer.")
                if st.button("Yes, delete everything", type="primary"):
                    records.clear_history()
                    st.session_state.saved_scans = set()
                    st.rerun()

    if who != "All patients":
        c1, c2 = st.columns([7, 5], gap="medium")
        with c1:
            with card("rec_trend"):
                card_title("chart", "Progress over time", f"{who} · confidence and affected area")
                if len(view) >= 2:
                    trend = view[["confidence", "area_percent"]].rename(
                        columns={"confidence": "Confidence %", "area_percent": "Affected area %"}).reset_index(drop=True)
                    trend.index = [f"Scan {i + 1}" for i in range(len(trend))]
                    st.line_chart(trend, color=[GREEN_BRIGHT, TAN], height=250)
                else:
                    html('<div class="note">Save at least two scans of this patient to see a trend.</div>')
        with c2:
            with card("rec_compare"):
                card_title("image", "Scan comparison", "Latest four scans")
                recent = view.iloc[::-1].head(4)
                cols = st.columns(2)
                for n, (_, row) in enumerate(recent.iterrows()):
                    path = records.scan_image_path(row["image_file"])
                    with cols[n % 2]:
                        if path:
                            st.image(str(path), width="stretch")
                        st.caption(f"{row['result']} · {row['confidence']}%  \n{row['time']}")


# =====================================================================
# PAGE 5 — MODEL INSIGHTS
# =====================================================================
def page_insights():
    page_header("Model", "Model Insights",
                "How the model was trained and how it performs on images it never saw during training.")

    stats([
        ("Test accuracy", f"{TEST_METRICS['accuracy']:.1%}", "unseen test images"),
        ("Training images", f"{sum(DATASET_COUNTS.values()):,}", "DermNet · Kaggle"),
        ("Classes", str(len(class_names)), " · ".join(class_names)),
        ("Base model", "MobileNetV2", "ImageNet · fine-tuned"),
    ])
    html('<div style="height:16px;"></div>')

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with card("ins_perf"):
            card_title("activity", "Per-class performance", "Test set")
            rows = "".join(f"<tr><td><b>{n}</b></td><td class='num'>{p:.2f}</td><td class='num'>{r:.2f}</td>"
                           f"<td class='num'>{f:.2f}</td></tr>" for n, (p, r, f) in TEST_METRICS["per_class"].items())
            html(f'<table class="tbl" style="margin-top:10px;"><tr><th>Class</th><th>Precision</th><th>Recall</th>'
                 f'<th>F1-score</th></tr>{rows}</table>')
            metrics_df = pd.DataFrame(
                {"Precision": [v[0] for v in TEST_METRICS["per_class"].values()],
                 "Recall": [v[1] for v in TEST_METRICS["per_class"].values()],
                 "F1-score": [v[2] for v in TEST_METRICS["per_class"].values()]},
                index=list(TEST_METRICS["per_class"].keys()))
            st.bar_chart(metrics_df, stack=False, color=[GREEN_BRIGHT, TAN, RUST], height=240)
            html('<div class="note"><b>Precision</b>: when the model says X, how often it is right. '
                 '<b>Recall</b>: of all real X images, how many it found. <b>F1</b>: balance of the two.</div>')
    with c2:
        with card("ins_data"):
            card_title("db", "Dataset", "Images per class · 70 / 15 / 15 split")
            dist = pd.DataFrame({"Images": list(DATASET_COUNTS.values())}, index=list(DATASET_COUNTS.keys()))
            st.bar_chart(dist, color=GREEN_BRIGHT, height=200, horizontal=True)
            html('<div class="note">Classes are imbalanced, so class weights were used during training to stop the '
                 'model from favouring Psoriasis.</div>')
        with card("ins_train"):
            card_title("layers", "Training setup")
            html("""
            <table class="tbl" style="margin-top:8px;">
              <tr><td>Input</td><td>224 × 224 RGB, rescaled to [-1, 1]</td></tr>
              <tr><td>Stage 1</td><td>Frozen MobileNetV2, new head trained (Adam 1e-3)</td></tr>
              <tr><td>Stage 2</td><td>Last 30 layers fine-tuned (Adam 1e-5)</td></tr>
              <tr><td>Regularisation</td><td>Augmentation, Dropout 0.3, EarlyStopping</td></tr>
            </table>
            """)

    plots = [("training_curves.png", "Training & validation accuracy / loss"),
             ("confusion_matrix.png", "Confusion matrix (test set)"),
             ("wrong_predictions.png", "Examples the model got wrong")]
    found = [(APP_DIR / f if (APP_DIR / f).exists() else APP_DIR / "assets" / f, cap) for f, cap in plots
             if (APP_DIR / f).exists() or (APP_DIR / "assets" / f).exists()]
    with card("ins_plots"):
        card_title("chart", "Training results", "Exported from the Colab notebook")
        if found:
            cols = st.columns(len(found))
            for col, (path, cap) in zip(cols, found):
                with col:
                    st.image(str(path), caption=cap, width="stretch")
        else:
            html('<div class="note">Put <b>training_curves.png</b>, <b>confusion_matrix.png</b> and '
                 '<b>wrong_predictions.png</b> (downloaded from Colab) next to app.py to show them here.</div>')

    with card("ins_tech"):
        card_title("brain", "AI techniques used in SkinAI", "Core methods behind the app")
        techniques = [
            ("Convolutional Neural Network", "Deep Learning", "Learns visual features — edges, textures, lesions — from images."),
            ("Transfer Learning + Fine-tuning", "Deep Learning", "Reuses MobileNetV2 trained on 1.4M ImageNet photos; last 30 layers fine-tuned."),
            ("Data Augmentation & Class Weights", "Machine Learning", "Random flips, rotations and zoom plus weighted loss against overfitting and imbalance."),
            ("Test-Time Augmentation", "Deep Learning", "Averages predictions over 5 views of the photo for a more stable answer."),
            ("Monte Carlo Dropout", "Uncertainty", "30 predictions with Dropout on; their spread and entropy give the certainty."),
            ("Grad-CAM", "Explainable AI", "Gradients of the last conv layer show which regions drove the decision."),
            ("Bayesian Inference", "Probabilistic Reasoning", "P(c | image, symptoms) ∝ P(c | image) · P(symptoms | c)."),
            ("K-Means Clustering", "Unsupervised Learning", "Groups pixel colours in CIE-Lab space to estimate the affected area."),
            ("Skin Detection (YCbCr)", "Computer Vision", "Rejects photos that are not skin (out-of-distribution input)."),
            ("Rule-based Expert System", "Knowledge-based AI", "IF-THEN rules turn the result into doctor-visit guidance."),
            ("TF-IDF Chatbot", "NLP", "Finds the closest known question with cosine similarity."),
            ("Human-in-the-loop Feedback", "Active Learning", "Doctor-corrected images are stored by label for retraining."),
            ("Knowledge graph + chaining", "Logic and KR", "Triples, IS-A inheritance, forward and backward chaining over FOL-style rules."),
            ("BFS, DFS, UCS and A*", "Search", "Find and compare paths between concepts in the knowledge graph."),
            ("Genetic algorithm + hill climbing", "Optimisation", "Choose the shortest useful symptom questionnaire."),
        ]
        rows = "".join(f"<tr><td><b>{t}</b></td><td><span class='tag'>{a}</span></td><td>{d}</td></tr>" for t, a, d in techniques)
        html(f'<table class="tbl" style="margin-top:10px;"><tr><th>Technique</th><th>Area</th><th>Role in SkinAI</th></tr>{rows}</table>')

    # ---- week 5: genetic algorithm + hill climbing ----
    ga = ga_results()
    with card("ins_ga"):
        card_title("activity", "Genetic algorithm: the best short questionnaire",
                   "Local search and GA on simulated patients · week 5")
        g1, g2 = st.columns([6, 5], gap="medium")
        with g1:
            import altair as alt
            hist = pd.DataFrame([{"Generation": i, "Series": name, "Fitness": h[key]}
                                 for i, h in enumerate(ga["ga"]["history"])
                                 for name, key in [("Best", "best"), ("Population mean", "mean")]])
            chart = alt.Chart(hist).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("Generation:Q", title="Generation"),
                y=alt.Y("Fitness:Q", scale=alt.Scale(zero=False), title="Fitness"),
                color=alt.Color("Series:N", scale=alt.Scale(domain=["Best", "Population mean"],
                                                            range=[GREEN_BRIGHT, FAINT]),
                                legend=alt.Legend(orient="bottom", title=None)),
            ).properties(height=230)
            st.altair_chart(chart, width="stretch")
        with g2:
            picked = optimizer.mask_to_questions(ga["ga"]["mask"])
            items = "".join(f"<li>{q}</li>" for q in picked)
            html(f'<div class="note" style="margin-top:0;">The GA keeps <b>{len(picked)} of 6</b> questions:</div>'
                 f'<ul style="margin:6px 0 0 18px;padding:0;font-size:0.88rem;line-height:1.55;">{items}</ul>')
        rows = [("Genetic algorithm", ga["ga"]), ("Hill climbing", ga["hc"]), ("Brute force (all 63)", ga["bf"]),
                ("Ask all 6 questions", ga["all"])]
        body = "".join(f"<tr><td><b>{name}</b></td><td class='num'>{optimizer.mask_str(r_['mask'])}</td>"
                       f"<td class='num'>{sum(r_['mask'])}</td><td class='num'>{r_['acc']:.1%}</td>"
                       f"<td class='num'>{r_['fitness']:.3f}</td></tr>" for name, r_ in rows)
        html(f'<table class="tbl" style="margin-top:8px;"><tr><th>Method</th><th>Chromosome</th><th>Questions</th>'
             f'<th>Accuracy</th><th>Fitness</th></tr>{body}</table>')
        html(f'<div class="note">Chromosome = 6 genes, one per question (1 = ask). Fitness = Naive Bayes accuracy on '
             f'3,000 simulated patients − 0.02 per question asked. Population 10, tournament selection, single-point '
             f'crossover, bit-flip mutation 0.1, elitism, 20 generations. The GA scored {ga["ga_evaluated"]} of '
             f'{ga["search_space"]} possible subsets and matched the brute-force optimum. With no questions the best '
             f'guess is right {ga["none_acc"]:.0%} of the time. Simulated data comes from the same likelihood tables, '
             f'so these are demonstration numbers, not clinical accuracy.</div>')

    # ---- weeks 1–2: agent view ----
    with card("ins_agent"):
        card_title("brain", "SkinAI as an intelligent agent", "PEAS, environment and paradigms · weeks 1–2")
        html("""
        <table class="tbl" style="margin-top:6px;">
          <tr><th>PEAS</th><th>SkinAI</th></tr>
          <tr><td><b>Performance</b></td><td>Correct class, honest confidence, safe referral when unsure, fast answer</td></tr>
          <tr><td><b>Environment</b></td><td>Skin photos (any light, angle, skin tone), patient answers, doctor feedback</td></tr>
          <tr><td><b>Actuators</b></td><td>Result screen, AI Guide advice, chatbot replies, PDF report, saved records</td></tr>
          <tr><td><b>Sensors</b></td><td>Upload or camera image, symptom questionnaire, typed questions, feedback form</td></tr>
        </table>
        <table class="tbl" style="margin-top:14px;">
          <tr><th>Environment property</th><th>SkinAI</th><th>Why</th></tr>
          <tr><td>Observable</td><td>Partially</td><td>One photo cannot show everything a doctor examines</td></tr>
          <tr><td>Deterministic</td><td>Stochastic</td><td>Lighting, camera and skin vary; MC Dropout is random by design</td></tr>
          <tr><td>Episodic</td><td>Episodic</td><td>Each scan is judged on its own</td></tr>
          <tr><td>Static</td><td>Static</td><td>The photo does not change while the model thinks</td></tr>
          <tr><td>Discrete</td><td>Continuous input, discrete output</td><td>Pixel values in, one of 3 classes out</td></tr>
          <tr><td>Agents</td><td>Single</td><td>No opponent, so adversarial search (minimax) does not apply</td></tr>
        </table>
        <div class="note">Agent type: a <b>learning agent</b>. Performance element = CNN + rules; critic = the doctor’s
        feedback; learning element = retraining on corrected images; problem generator = the Uncertain state that asks
        for a doctor. It combines all three paradigms: symbolic (expert-system rules), sub-symbolic (CNN) and
        statistical (Naive Bayes, Monte Carlo Dropout).</div>
        """)

    # ---- week 16: model card ----
    with card("ins_card"):
        card_title("shield", "Model card", "Responsible AI · week 16")
        html(f"""
        <table class="tbl" style="margin-top:6px;">
          <tr><td><b>Purpose</b></td><td>Educational first hint for Acne, Eczema, Psoriasis; not a diagnosis</td></tr>
          <tr><td><b>Data</b></td><td>3,874 DermNet images (Kaggle), 70 / 15 / 15 stratified split</td></tr>
          <tr><td><b>Model</b></td><td>MobileNetV2, transfer learning, fine-tuned last 30 layers</td></tr>
          <tr><td><b>Performance</b></td><td>{TEST_METRICS['accuracy']:.1%} test accuracy; Psoriasis recall 0.53 is the weak spot</td></tr>
          <tr><td><b>Bias risks</b></td><td>Mostly clinical photos; darker skin tones and phone photos may be under-represented</td></tr>
          <tr><td><b>Transparency</b></td><td>Grad-CAM heatmap, certainty score, rules fired, chatbot match scores</td></tr>
          <tr><td><b>Privacy</b></td><td>Runs locally; records stay on this computer and are excluded from GitHub</td></tr>
          <tr><td><b>Accountability</b></td><td>Human-in-the-loop: below 60% confidence the AI refers to a doctor; doctors can correct it</td></tr>
        </table>
        """)

    # ---- course coverage ----
    with card("ins_course"):
        card_title("layers", "Course coverage", "Where each week of the AI course appears in SkinAI")
        weeks = [
            ("1", "AI, history, paradigms", "Symbolic rules + sub-symbolic CNN + statistical Bayes in one system", "Whole app"),
            ("2", "Agents, PEAS", "PEAS table, environment types, learning-agent design", "Insights"),
            ("3", "Uninformed search", "BFS, DFS and UCS over the knowledge graph", "Reasoning"),
            ("4", "Informed search, A*", "A* with an admissible hop heuristic, nodes expanded compared", "Reasoning"),
            ("5", "Local search, GA", "Hill climbing and a genetic algorithm choose the questionnaire", "Insights, Analyze ★"),
            ("6", "Adversarial search", "Not used: diagnosis has no opponent (single-agent environment)", "—"),
            ("7", "NLP", "Tokenize, stop words, stemming, TF-IDF, cosine similarity chatbot", "Assistant"),
            ("8", "Logic, KR", "Triples, semantic network, FOL rules, forward and backward chaining", "Reasoning, AI Guide"),
            ("10", "Machine learning", "Supervised CNN, unsupervised K-Means, human feedback loop", "Analyze"),
            ("11", "Data preprocessing", "Resize, scaling to [−1, 1], augmentation, class weights, corrupt-file check", "Training"),
            ("12", "Naive Bayes, evaluation", "Symptom fusion, train/val/test split, precision, recall, F1", "Analyze, Insights"),
            ("13", "Perceptron, neurons", "Output layer: 3 neurons, z = w·x + b over 1,280 features, softmax", "Model"),
            ("14", "Deep learning", "CNN layers, ReLU6, backprop, Adam, epochs, dropout, early stopping", "Model"),
            ("15", "RAG, CAG", "Retrieval step: top-3 knowledge entries by cosine similarity (no LLM)", "Assistant"),
            ("16", "Responsible AI", "Model card, bias notes, privacy, explainability, human-in-the-loop", "Insights"),
        ]
        body = "".join(f"<tr><td class='num'><b>{w}</b></td><td>{t}</td><td>{d}</td><td><span class='tag'>{p}</span></td></tr>"
                       for w, t, d, p in weeks)
        html(f'<table class="tbl" style="margin-top:6px;"><tr><th>Week</th><th>Topic</th><th>In SkinAI</th>'
             f'<th>Where</th></tr>{body}</table>')
        html('<div class="note">14 of 15 taught weeks are used in working code. Week 6 is left out on purpose.</div>')

    with card("ins_fb"):
        card_title("steth", "Doctor feedback", "Human-in-the-loop review of AI results")
        fb = records.load_feedback()
        if fb.empty:
            html('<div class="note">No doctor feedback yet. It appears here once a doctor confirms or corrects a result '
                 'on the Analyze page.</div>')
        else:
            correct = fb["ai_correct"].astype(str).str.lower().eq("true")
            html('<div style="height:10px;"></div>')
            stats([
                ("Reviewed", str(len(fb)), "scans checked"),
                ("AI agreed", f"{correct.mean():.0%}", "doctor said correct"),
                ("Corrections", str(int((~correct).sum())), "saved for retraining"),
                ("Labels", str(fb["true_label"].nunique()), "in feedback set"),
            ])
            html('<div style="height:12px;"></div>')
            fb_view = fb[["time", "predicted", "confidence", "ai_correct", "true_label", "notes"]].rename(columns={
                "time": "Date & time", "predicted": "AI said", "confidence": "Confidence %",
                "ai_correct": "AI correct?", "true_label": "Doctor's label", "notes": "Notes"}).fillna("")
            st.dataframe(fb_view.iloc[::-1], hide_index=True, width="stretch")


# =====================================================================
# Router
# =====================================================================
{"Analyze": page_analyze, "Assistant": page_chat, "Reasoning": page_reasoning,
 "Patient Records": page_records, "Model Insights": page_insights}[page]()
