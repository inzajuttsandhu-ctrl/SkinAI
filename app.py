"""
SkinAI – Streamlit web app
Run:  streamlit run app.py
Needs skinai_model.keras and class_names.json in the same folder.
Needs .streamlit/config.toml (dark theme) in the same folder too.
Educational prototype only – NOT a medical diagnostic tool.
"""
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

IMG_SIZE = (224, 224)          # must match the size used in training
LOW_CONFIDENCE = 0.60          # below this we warn the user

# ---- Dark Beige Boxes & Deep Forest Green Accents Palette ----
BG           = "#160E0A"       # Deep warm dark canvas
SIDEBAR_BG   = "#1D140F"       # Warm dark sidebar
CARD_BG      = "#3A2D22"       # Rich dark beige / warm umber box fill
CARD_DARK    = "#2C2219"       # Slightly deeper dark beige for inner dropzone & status
BORDER       = "#5A4737"       # Warm beige-brown border
BORDER_SOFT  = "#4A3A2D"       # Subtle dark beige border

GREEN_DARK   = "#1F4E2E"       # Deep forest green fill (button, badge, pill)
GREEN_HOVER  = "#27613A"       # Deeper forest green hover
GREEN_ACCENT = "#4E8B63"       # Muted dark-medium green for SVG icons & indicator dot
GREEN_TEXT   = "#B8DEC4"       # Soft readable mint-sage text on dark green

TAN          = "#D49B54"       # Warm ochre/tan for Eczema pill
TAN_SOFT     = "#332518"

RUST         = "#C96A5B"       # Muted terracotta/maroon for Psoriasis pill
RUST_SOFT    = "#361E1B"

NOTICE_BG    = "#3B2B1C"       # Warm dark beige-amber notice fill
NOTICE_BDR   = "#6E4E30"
NOTICE_ICON  = "#D99B4E"

TEXT         = "#F2ECE6"       # Crisp warm off-white text
MUTED        = "#B8ABA0"       # Warm sand-taupe secondary text

CLASS_COLORS = [(GREEN_TEXT, GREEN_DARK), (TAN, TAN_SOFT), (RUST, RUST_SOFT)]

st.set_page_config(
    page_title="SkinAI — AI Dermatology Classifier",
    page_icon="🔬",
    layout="centered"
)

st.markdown(f"""
<style>
    /* Global Background & Typography */
    [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
        background-color: {BG} !important;
        color: {TEXT} !important;
    }}
    [data-testid="stHeader"] {{
        background-color: transparent !important;
    }}
    .block-container {{
        max-width: 780px;
        padding-top: 2.2rem;
        padding-bottom: 2.5rem;
    }}

    /* Remove default markdown wrapper borders */
    [data-testid="stMarkdownContainer"], [data-testid="stMarkdown"] {{
        border: none !important;
        outline: none !important;
    }}

    /* Sidebar Styling */
    [data-testid="stSidebar"] {{
        background-color: {SIDEBAR_BG} !important;
        border-right: 1px solid {BORDER_SOFT} !important;
    }}
    [data-testid="stSidebar"] * {{
        color: {TEXT} !important;
    }}
    [data-testid="stSidebar"] hr {{
        border-color: {BORDER_SOFT} !important;
        margin: 14px 0 !important;
    }}

    /* Top Header Card (Dark Beige) */
    .skinai-header {{
        background-color: {CARD_BG};
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 24px 28px;
        margin-bottom: 14px;
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 16px;
    }}
    .skinai-header h1 {{
        margin: 0;
        font-size: 1.85rem;
        color: {TEXT};
        font-weight: 700;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }}
    .skinai-header p {{
        margin: 8px 0 0 0;
        color: {MUTED};
        font-size: 0.92rem;
    }}
    .skinai-badge {{
        border: 1px solid {GREEN_ACCENT};
        color: {GREEN_TEXT};
        background-color: {GREEN_DARK};
        border-radius: 6px;
        padding: 5px 12px;
        font-size: 0.76rem;
        font-weight: 500;
        white-space: nowrap;
    }}

    /* Notice Box (Dark Beige-Amber) */
    .skinai-warning {{
        background-color: {NOTICE_BG};
        border: 1px solid {NOTICE_BDR};
        color: {TEXT};
        padding: 14px 18px;
        border-radius: 10px;
        margin-bottom: 16px;
        font-size: 0.88rem;
        line-height: 1.45;
        display: flex;
        align-items: flex-start;
        gap: 12px;
    }}
    .skinai-warning b {{
        color: {TEXT};
        font-weight: 600;
    }}

    /* Result / Content Cards (Dark Beige) */
    .skinai-card {{
        background-color: {CARD_BG};
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 22px;
        margin-bottom: 14px;
    }}
    .skinai-card h3 {{
        color: {TEXT};
        margin-top: 0;
        font-weight: 600;
        font-size: 1.05rem;
    }}

    /* Uploader Frame & Dropzone (Dark Beige) */
    [data-testid="stFileUploader"] {{
        background-color: {CARD_BG};
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 14px;
    }}
    [data-testid="stFileUploaderDropzone"] {{
        border: 1.5px dashed {BORDER} !important;
        border-radius: 10px !important;
        background-color: {CARD_DARK} !important;
        padding: 36px 20px !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
        transition: border-color 0.2s ease;
    }}
    [data-testid="stFileUploaderDropzone"]:hover {{
        border-color: {GREEN_ACCENT} !important;
    }}
    [data-testid="stFileUploaderDropzoneInstructions"] {{
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        text-align: center !important;
        margin-bottom: 12px !important;
    }}
    [data-testid="stFileUploaderDropzoneInstructions"] svg {{
        fill: {MUTED} !important;
        width: 34px !important;
        height: 34px !important;
        margin-bottom: 8px !important;
    }}
    [data-testid="stFileUploaderDropzoneInstructions"] span {{
        color: {TEXT} !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
    }}
    [data-testid="stFileUploaderDropzoneInstructions"] small {{
        color: {MUTED} !important;
        font-size: 0.82rem !important;
        margin-top: 4px !important;
    }}

    /* Deep Forest Green Upload & Analyze Buttons */
    [data-testid="stFileUploaderDropzone"] button,
    .stButton > button {{
        background-color: {GREEN_DARK} !important;
        color: {TEXT} !important;
        border: 1px solid {GREEN_ACCENT} !important;
        border-radius: 7px !important;
        font-weight: 600 !important;
        transition: background-color 0.2s ease;
    }}
    [data-testid="stFileUploaderDropzone"] button {{
        padding: 8px 20px !important;
        font-size: 0.88rem !important;
        margin-top: 4px !important;
    }}
    .stButton > button {{
        padding: 10px 20px !important;
        border-radius: 8px !important;
        margin-top: 8px !important;
    }}
    [data-testid="stFileUploaderDropzone"] button:hover,
    .stButton > button:hover {{
        background-color: {GREEN_HOVER} !important;
    }}

    /* Pills & Badges */
    .skinai-pill {{
        display: inline-block;
        border-radius: 999px;
        padding: 4px 13px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 3px 5px 3px 0;
        border: 1px solid;
    }}
    .skinai-result-pill {{
        display: inline-block;
        border-radius: 999px;
        padding: 8px 20px;
        font-size: 1.1rem;
        font-weight: 700;
        margin: 6px 0 16px 0;
        border: 1px solid;
    }}

    /* Bottom Status Bar (Dark Beige) */
    .skinai-status {{
        background-color: {CARD_BG};
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 13px 18px;
        color: {TEXT};
        font-size: 0.88rem;
        display: flex;
        align-items: center;
        gap: 11px;
    }}
    .skinai-dot {{
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background-color: {GREEN_ACCENT};
        display: inline-block;
        flex-shrink: 0;
    }}

    /* Probability Bars */
    .skinai-classrow {{
        display: flex;
        justify-content: space-between;
        font-weight: 500;
        color: {TEXT};
        margin-top: 12px;
        margin-bottom: 4px;
        font-size: 0.9rem;
    }}
    .stProgress > div > div > div > div {{ background-color: #4CD17E !important; }}
    .stProgress > div > div > div {{ background-color: #FFFFFF !important; }}

    [data-testid="stImage"] img {{
        border-radius: 10px;
    }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model("skinai_model.keras")
    with open("class_names.json") as f:
        class_names = json.load(f)
    return model, class_names


def preprocess(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(image, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def pill_colors(i):
    return CLASS_COLORS[i % len(CLASS_COLORS)]


# ---------------- UI ----------------
try:
    model, class_names = load_model_and_classes()
except Exception as e:
    st.error(f"Could not load model files. Make sure skinai_model.keras and "
             f"class_names.json are next to app.py.\n\nDetails: {e}")
    st.stop()

# Clean Professional Microscope SVG (Deep Green Accent)
MICROSCOPE_SVG_LG = f"""<svg width="34" height="34" viewBox="0 0 24 24" fill="none"
    stroke="{GREEN_ACCENT}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
    <path d="M6 18h8"/>
    <path d="M3 22h18"/>
    <path d="M14 22a7 7 0 1 0 0-14h-1"/>
    <path d="M9 14h2"/>
    <path d="M9 12a2 2 0 0 1-2-2V6h6v4a2 2 0 0 1-2 2Z"/>
    <path d="M12 6V3a1 1 0 0 0-1-1H9a1 1 0 0 0-1 1v3"/>
</svg>"""

MICROSCOPE_SVG_SM = f"""<svg width="24" height="24" viewBox="0 0 24 24" fill="none"
    stroke="{GREEN_ACCENT}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round">
    <path d="M6 18h8"/>
    <path d="M3 22h18"/>
    <path d="M14 22a7 7 0 1 0 0-14h-1"/>
    <path d="M9 14h2"/>
    <path d="M9 12a2 2 0 0 1-2-2V6h6v4a2 2 0 0 1-2 2Z"/>
    <path d="M12 6V3a1 1 0 0 0-1-1H9a1 1 0 0 0-1 1v3"/>
</svg>"""

ALERT_SVG = f"""<svg width="18" height="18" viewBox="0 0 24 24" fill="none"
    stroke="{NOTICE_ICON}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"
    style="flex-shrink:0; margin-top:2px;">
    <path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>
    <path d="M12 9v4"/>
    <path d="M12 17h.01"/>
</svg>"""

INPUT_SVG = f"""<svg width="15" height="15" viewBox="0 0 24 24" fill="none"
    stroke="{MUTED}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"
    style="vertical-align:-2px; margin-right:6px;">
    <rect width="18" height="18" x="3" y="3" rx="2"/>
    <path d="M9 9h.01"/>
    <path d="M15 9h.01"/>
    <path d="M9 15h6"/>
</svg>"""

# Sidebar
with st.sidebar:
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:10px; margin-bottom:2px;">
        {MICROSCOPE_SVG_SM}
        <span style="font-size:1.35rem; font-weight:700; color:{TEXT};">SkinAI</span>
    </div>
    <div style="color:{MUTED}; font-size:0.8rem; margin-left:34px;">University AI Research Project</div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f'<div style="font-size:1.05rem; font-weight:700; margin-bottom:12px;">About</div>', unsafe_allow_html=True)

    st.markdown(f'<div style="font-size:0.82rem; font-weight:600; color:{MUTED};">Model</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:0.88rem; margin-bottom:14px; line-height:1.4;">MobileNetV2 (Transfer Learning) + custom classifier head</div>', unsafe_allow_html=True)

    st.markdown(f'<div style="font-size:0.82rem; font-weight:600; color:{MUTED}; margin-bottom:6px;">Classes</div>', unsafe_allow_html=True)
    pills_html = "".join(
        f'<span class="skinai-pill" style="color:{c};background-color:{s};border-color:{c}55;">{name}</span>'
        for name, (c, s) in zip(class_names, (pill_colors(i) for i in range(len(class_names))))
    )
    st.markdown(f'<div style="margin-bottom:16px;">{pills_html}</div>', unsafe_allow_html=True)

    st.markdown(f'<div style="font-size:0.82rem; font-weight:600; color:{MUTED}; margin-bottom:4px;">Input</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:0.88rem;">{INPUT_SVG}224 × 224 RGB image</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f'<div style="font-size:0.75rem; color:{MUTED}; line-height:1.4;">TensorFlow / Keras • Streamlit Web UI • Prototype v2.1</div>', unsafe_allow_html=True)

# Main Header Card
st.markdown(f"""
<div class="skinai-header">
    <div>
        <div style="display:flex; align-items:center; gap:12px;">
            {MICROSCOPE_SVG_LG}
            <h1>SkinAI</h1>
        </div>
        <p>AI-Powered Skin Condition Image Classification • University AI Project</p>
    </div>
    <span class="skinai-badge">Educational Research Prototype</span>
</div>
""", unsafe_allow_html=True)

# Disclaimer Banner
st.markdown(f"""
<div class="skinai-warning">
    {ALERT_SVG}
    <div><b>Notice:</b> Educational prototype only. This is not a medical diagnosis. Please consult a qualified dermatologist for any skin concern.</div>
</div>
""", unsafe_allow_html=True)

STETHOSCOPE_SVG = f"""<svg width="18" height="18" viewBox="0 0 24 24" fill="none"
    stroke="{GREEN_ACCENT}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"
    style="flex-shrink:0; margin-top:2px;">
    <path d="M4.8 2.3A.3.3 0 1 0 4.8 2.3"/>
    <path d="M8 2v4a4 4 0 0 1-4 4v0a4 4 0 0 0-4 4v2a6 6 0 0 0 6 6 6 6 0 0 0 6-6v-2"/>
    <path d="M12 12a4 4 0 0 0 4-4V2"/>
    <circle cx="20" cy="10" r="2"/>
</svg>"""

# Simple rule-based guidance per class — plain-language next steps, not a diagnosis.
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


def render_ai_guide(predicted_class, confidence):
    advice = CLASS_ADVICE.get(predicted_class)
    if confidence < LOW_CONFIDENCE or advice is None:
        body = ("The result isn't confident enough to go on. Please show this image "
                "to a dermatologist for a proper diagnosis.")
    else:
        body = (f"{advice['tip']} <b>See a doctor if</b> {advice['see_doctor_if']}")

    st.markdown(f"""
    <div class="skinai-warning" style="margin-top:8px;">
        {STETHOSCOPE_SVG}
        <div><b>AI Guide:</b> {body}
            <div style="color:{MUTED}; font-size:0.8rem; margin-top:6px;">
                This is an automated suggestion, not a medical diagnosis.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# Image input — upload a file, or take a photo with the camera
tab_upload, tab_camera = st.tabs(["📤 Upload Image", "📷 Take a Photo"])

image = None
with tab_upload:
    uploaded = st.file_uploader(
        "Upload Skin Image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed"
    )
    if uploaded is not None:
        image = Image.open(uploaded)

with tab_camera:
    photo = st.camera_input("Take a photo", label_visibility="collapsed")
    if photo is not None:
        image = Image.open(photo)

if image is not None:
    st.markdown('<div class="skinai-card">', unsafe_allow_html=True)
    st.image(image, caption="Current patient image (224 × 224 input)", use_container_width=True)
    analyze = st.button("Analyze Skin Image", type="primary", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if analyze:
        with st.spinner("Analyzing image..."):
            probs = model.predict(preprocess(image), verbose=0)[0]

        top = int(np.argmax(probs))
        confidence = float(probs[top])
        top_color, top_soft = pill_colors(list(class_names).index(class_names[top]))

        st.markdown(f"""
        <div class="skinai-card">
            <h3>Classification Result</h3>
            <span class="skinai-result-pill" style="color:{top_color};background-color:{top_soft};border-color:{top_color}55;">
                {class_names[top]} — {confidence:.1%}
            </span>
        """, unsafe_allow_html=True)

        if confidence < LOW_CONFIDENCE:
            st.markdown(f"""
            <div class="skinai-warning" style="margin-top:8px;">
                {ALERT_SVG}
                <div>The model confidence is below 60%. The image may be unclear or outside the trained skin condition categories.</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f'<div style="font-size:0.88rem; font-weight:600; color:{MUTED}; margin-top:8px;">Class Confidence Breakdown</div>', unsafe_allow_html=True)
        order = np.argsort(probs)[::-1]
        for i in order:
            st.markdown(
                f'<div class="skinai-classrow"><span>{class_names[i]}</span>'
                f'<span>{probs[i]:.1%}</span></div>',
                unsafe_allow_html=True
            )
            st.progress(float(probs[i]))

        st.markdown('</div>', unsafe_allow_html=True)

        render_ai_guide(class_names[top], confidence)
else:
    st.markdown("""
    <div class="skinai-status">
        <span class="skinai-dot"></span>
        <span>Ready to analyze. Upload or take a photo of the current patient to begin classification.</span>
    </div>
    """, unsafe_allow_html=True)
