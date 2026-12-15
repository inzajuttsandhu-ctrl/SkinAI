"""
SkinAI – patient records, doctor feedback and PDF reports.
Everything is stored locally in the "skinai_data" folder next to app.py.

  skinai_data/
    scan_history.csv          one row per saved scan
    scans/<scan_id>.jpg       small copy of each saved photo
    feedback.csv              doctor says if the AI was right or wrong
    feedback_images/<Class>/  photos sorted by the doctor's correct label
                              (ready to be added to the training data later)
"""
import csv
import io
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
from fpdf import FPDF

DATA_DIR = Path(__file__).resolve().parent / "skinai_data"
SCANS_DIR = DATA_DIR / "scans"
FEEDBACK_IMG_DIR = DATA_DIR / "feedback_images"
HISTORY_CSV = DATA_DIR / "scan_history.csv"
FEEDBACK_CSV = DATA_DIR / "feedback.csv"

HISTORY_COLS = ["scan_id", "time", "patient", "age", "gender", "result", "confidence",
                "uncertain", "certainty", "area_percent", "symptoms_used", "image_file"]
FEEDBACK_COLS = ["time", "scan_id", "predicted", "confidence", "ai_correct", "true_label",
                 "notes", "image_file"]


def new_scan_id():
    return datetime.now().strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:6]


def _append(path, cols, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        if new_file:
            writer.writeheader()
        writer.writerow({c: row.get(c, "") for c in cols})


def _read(path, cols):
    if not path.exists():
        return pd.DataFrame(columns=cols)
    return pd.read_csv(path, encoding="utf-8")


# ---------------------------------------------------------------------------
# Patient records
# ---------------------------------------------------------------------------
def save_scan(scan_id, patient, image, res):
    SCANS_DIR.mkdir(parents=True, exist_ok=True)
    img_path = SCANS_DIR / f"{scan_id}.jpg"
    image.convert("RGB").resize((224, 224)).save(img_path, quality=90)
    _append(HISTORY_CSV, HISTORY_COLS, {
        "scan_id": scan_id,
        "time": res["time"],
        "patient": patient.get("name") or "Unnamed",
        "age": patient.get("age") or "",
        "gender": patient.get("gender") or "",
        "result": res["result_label"],
        "confidence": round(res["confidence"] * 100, 1),
        "uncertain": res["uncertain"],
        "certainty": res["uncertainty"]["level"],
        "area_percent": round(res["area"]["percent"], 1),
        "symptoms_used": res["symptoms_used"],
        "image_file": str(img_path.relative_to(DATA_DIR)),
    })


def load_history():
    return _read(HISTORY_CSV, HISTORY_COLS)


def scan_image_path(rel):
    p = DATA_DIR / str(rel)
    return p if p.exists() else None


def clear_history():
    if HISTORY_CSV.exists():
        HISTORY_CSV.unlink()
    if SCANS_DIR.exists():
        for f in SCANS_DIR.glob("*.jpg"):
            f.unlink()


# ---------------------------------------------------------------------------
# Doctor feedback (human-in-the-loop)
# ---------------------------------------------------------------------------
def save_feedback(scan_id, image, predicted, confidence, ai_correct, true_label, notes=""):
    folder = FEEDBACK_IMG_DIR / true_label
    folder.mkdir(parents=True, exist_ok=True)
    img_path = folder / f"{scan_id}.jpg"
    image.convert("RGB").save(img_path, quality=95)
    _append(FEEDBACK_CSV, FEEDBACK_COLS, {
        "time": datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "scan_id": scan_id,
        "predicted": predicted,
        "confidence": round(confidence * 100, 1),
        "ai_correct": ai_correct,
        "true_label": true_label,
        "notes": notes,
        "image_file": str(img_path.relative_to(DATA_DIR)),
    })


def load_feedback():
    return _read(FEEDBACK_CSV, FEEDBACK_COLS)


# ---------------------------------------------------------------------------
# PDF report
# ---------------------------------------------------------------------------
def _safe(text):
    """The built-in PDF font only supports Latin-1 characters."""
    text = str(text)
    for a, b in {"—": "-", "–": "-", "×": "x", "±": "+/-", "∝": "~", "°": " deg",
                 "‘": "'", "’": "'", "“": '"', "”": '"', "•": "-", "…": "..."}.items():
        text = text.replace(a, b)
    return text.encode("latin-1", "replace").decode("latin-1")


class _ReportPDF(FPDF):
    GREEN = (24, 24, 27)      # header bar: graphite
    ACCENT = (194, 120, 10)   # section titles: amber
    DARK = (44, 34, 25)
    MUTED = (110, 100, 92)

    def header(self):
        self.set_fill_color(*self.GREEN)
        self.rect(0, 0, 210, 26, "F")
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 18)
        self.set_xy(12, 6)
        self.cell(0, 8, "SkinAI - Skin Analysis Report")
        self.set_font("Helvetica", "", 9)
        self.set_xy(12, 15)
        self.cell(0, 6, "AI-powered skin condition classification - University AI Project")
        self.set_y(32)

    def footer(self):
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*self.MUTED)
        self.cell(0, 5, _safe("Educational prototype only. NOT a medical diagnosis. "
                              "Please consult a qualified dermatologist."), align="C")
        self.ln(4)
        self.cell(0, 5, f"Page {self.page_no()}", align="C")

    def section(self, title):
        self.ln(3)
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(*self.ACCENT)
        self.cell(0, 7, _safe(title), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(200, 190, 180)
        self.line(self.l_margin, self.get_y(), 210 - self.r_margin, self.get_y())
        self.ln(2)
        self.set_text_color(*self.DARK)

    def kv(self, key, value):
        self.set_font("Helvetica", "B", 10)
        self.cell(48, 6, _safe(key))
        self.set_font("Helvetica", "", 10)
        self.multi_cell(0, 6, _safe(value), new_x="LMARGIN", new_y="NEXT")

    def para(self, text, size=10):
        self.set_font("Helvetica", "", size)
        self.multi_cell(0, 5.5, _safe(text), new_x="LMARGIN", new_y="NEXT")


def build_pdf(res, patient, class_names, image, guide, test_accuracy):
    pdf = _ReportPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(12, 12, 12)
    pdf.add_page()

    pdf.section("Patient & Scan Details")
    pdf.kv("Patient name", patient.get("name") or "Not provided")
    age = patient.get("age")
    pdf.kv("Age / Gender", f"{age if age else '-'}  /  {patient.get('gender') or '-'}")
    pdf.kv("Date & time", res["time"])
    pdf.kv("Scan ID", res["scan_id"])

    pdf.section("AI Result")
    pdf.kv("Result", res["result_label"])
    pdf.kv("Confidence", f"{res['confidence']:.1%}")
    pdf.kv("Model certainty", f"{res['uncertainty']['level']} ({res['uncertainty']['certainty']:.0%}, "
                              f"Monte Carlo Dropout, {res['uncertainty']['runs']} runs)")
    pdf.kv("Affected area", f"about {res['area']['percent']:.1f}% of visible skin (K-Means estimate)")
    pdf.kv("Skin check", f"{res['skin']['percent']:.0f}% skin-coloured pixels")
    q = res["quality"]
    pdf.kv("Image quality", f"{'Sharp' if q['sharp_ok'] else 'Blurry'}, {q['light_label']}")

    # probability table
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_fill_color(235, 228, 218)
    col = [50, 45, 45, 46]
    for w, h in zip(col, ["Condition", "Single view", "TTA (5 views)", "With symptoms"]):
        pdf.cell(w, 7, h, border=1, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 10)
    for i, name in enumerate(class_names):
        fused = f"{res['fused_probs'][i]:.1%}" if res["symptoms_used"] else "-"
        for w, v in zip(col, [name, f"{res['single_probs'][i]:.1%}", f"{res['tta_probs'][i]:.1%}", fused]):
            pdf.cell(w, 7, v, border=1)
        pdf.ln()

    # images
    pdf.section("Visual Explanation")
    tiles = [(image.convert("RGB").resize((224, 224)), "Input image")]
    if res.get("overlay") is not None:
        tiles.append((res["overlay"], "Grad-CAM heatmap"))
    tiles.append((res["area"]["overlay"], "Affected area (K-Means)"))
    size, gap = 58, 6
    x0, y0 = pdf.l_margin, pdf.get_y()
    if y0 + size + 10 > 297 - 18:
        pdf.add_page()
        y0 = pdf.get_y()
    with tempfile.TemporaryDirectory() as tmp:
        for k, (img, caption) in enumerate(tiles):
            path = Path(tmp) / f"tile{k}.png"
            img.save(path)
            x = x0 + k * (size + gap)
            pdf.image(str(path), x=x, y=y0, w=size, h=size)
            pdf.set_xy(x, y0 + size + 1)
            pdf.set_font("Helvetica", "", 8)
            pdf.set_text_color(*pdf.MUTED)
            pdf.cell(size, 5, caption, align="C")
    pdf.set_text_color(*pdf.DARK)
    pdf.set_y(y0 + size + 8)
    pdf.para("Grad-CAM: red/yellow areas influenced the prediction most. "
             "Highlighted overlay: the region K-Means grouped as most inflamed.", size=9)

    pdf.section("AI Guide")
    pdf.para(guide)

    pdf.section("About the Model")
    pdf.para(f"MobileNetV2 CNN with transfer learning and fine-tuning, trained on 3,874 DermNet images "
             f"(Acne, Eczema, Psoriasis). Test accuracy: {test_accuracy:.1%}. Prediction uses "
             f"Test-Time Augmentation; symptom answers (if given) are combined using Bayes' rule.",
             size=9)

    buf = io.BytesIO(pdf.output())
    return buf.getvalue()
