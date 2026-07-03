import json
import os
import re
from datetime import datetime
from pathlib import Path
from langchain.tools import tool

REPORTS_DIR = Path(__file__).parent.parent / "data" / "reports"


def _ensure_reports_dir():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def _has_arabic(text: str) -> bool:
    """Check if text contains Arabic characters."""
    return bool(re.search(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]', text))


def _clean_text(text: str) -> str:
    """Clean text for PDF output - remove markdown and special chars."""
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # Remove **bold**
    text = re.sub(r'\*([^*]+)\*', r'\1', text)  # Remove *italic*
    text = re.sub(r'#{1,6}\s+', '', text)  # Remove headers
    text = re.sub(r'`([^`]+)`', r'\1', text)  # Remove code
    text = re.sub(r'<[^>]+>', '', text)  # Remove HTML
    return text.strip()


def generate_diagnosis_report(
    vehicle_info: dict,
    obd_data: dict,
    predictions: list,
    safety_rules: list,
    diagnosis: dict,
    investigation_log: list = None,
    language: str = "ar",
) -> str:
    """Generate a PDF diagnosis report with Unicode support."""
    try:
        from fpdf import FPDF
    except ImportError:
        return json.dumps({"error": "fpdf2 not installed. Run: pip install fpdf2"})

    _ensure_reports_dir()

    pdf = FPDF()
    pdf.add_page()

    font_dir = Path(__file__).parent.parent / "data" / "fonts"
    arabic_font_path = font_dir / "NotoSansArabic-Regular.ttf"
    latin_font_path = font_dir / "NotoSans-Regular.ttf"

    has_arabic_font = arabic_font_path.exists()
    has_latin_font = latin_font_path.exists()

    if has_arabic_font:
        pdf.add_font("NotoArabic", "", str(arabic_font_path), uni=True)
    if has_latin_font:
        pdf.add_font("NotoLatin", "", str(latin_font_path), uni=True)

    # Helper to set font based on text content
    def set_font_for_text(text, size=12):
        if _has_arabic(text) and has_arabic_font:
            pdf.set_font("NotoArabic", size=size)
        elif has_latin_font:
            pdf.set_font("NotoLatin", size=size)
        else:
            pdf.set_font("Helvetica", size=size)

    # Helper to write text safely
    def write_text(text, ln=True):
        cleaned = _clean_text(text)
        if not cleaned:
            return
        set_font_for_text(cleaned)
        try:
            if ln:
                pdf.multi_cell(0, 8, cleaned)
            else:
                pdf.cell(0, 8, cleaned)
        except Exception:
            # Fallback: try to encode only ASCII
            ascii_text = cleaned.encode('ascii', 'ignore').decode('ascii')
            if ascii_text.strip():
                pdf.set_font("Helvetica", size=12)
                if ln:
                    pdf.multi_cell(0, 8, ascii_text)
                else:
                    pdf.cell(0, 8, ascii_text)

    # Header
    pdf.set_fill_color(59, 130, 246)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font_size(20)
    if has_latin_font:
        pdf.set_font("NotoLatin", size=20)
    else:
        pdf.set_font("Helvetica", size=20)
    pdf.cell(0, 15, "OBD-II Diagnostic Report", ln=True, align="C", fill=True)
    pdf.set_font_size(10)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align="C", fill=True)
    pdf.ln(10)

    # Vehicle Info
    pdf.set_text_color(0, 0, 0)
    pdf.set_font_size(14)
    pdf.set_fill_color(240, 240, 240)
    if has_latin_font:
        pdf.set_font("NotoLatin", size=14)
    else:
        pdf.set_font("Helvetica", size=14)
    pdf.cell(0, 10, "Vehicle Information", ln=True, fill=True)
    pdf.set_font_size(11)
    make = str(vehicle_info.get("make", "N/A"))
    model = str(vehicle_info.get("model", "N/A"))
    year = str(vehicle_info.get("year", "N/A"))
    pdf.cell(0, 8, f"Make: {make}  |  Model: {model}  |  Year: {year}", ln=True)
    pdf.ln(5)

    # OBD Data
    pdf.set_font_size(14)
    pdf.set_fill_color(240, 240, 240)
    pdf.cell(0, 10, "OBD Sensor Data", ln=True, fill=True)
    pdf.set_font_size(9)

    col_width = 60
    row_height = 6
    features = list(obd_data.keys())
    for i in range(0, len(features), 3):
        for j in range(3):
            if i + j < len(features):
                feat = features[i + j]
                val = obd_data[feat]
                pdf.cell(col_width, row_height, f"{feat}: {val}")
        pdf.ln(row_height)
    pdf.ln(5)

    # Predictions
    if predictions:
        pdf.set_font_size(14)
        pdf.set_fill_color(240, 240, 240)
        pdf.cell(0, 10, "Model Predictions", ln=True, fill=True)
        pdf.set_font_size(10)

        for pred in predictions:
            label = str(pred.get("label", "unknown")).replace("_", " ").title()
            conf = pred.get("confidence", 0)
            source = str(pred.get("source", "model"))
            unc = pred.get("uncertainty", 0)

            pdf.set_fill_color(255, 248, 230)
            pdf.cell(80, 8, label, fill=True)
            pdf.cell(30, 8, f"{conf}%", fill=True)
            pdf.cell(30, 8, f"({source})", fill=True)
            if unc:
                pdf.cell(30, 8, f"+/- {unc:.3f}", fill=True)
            pdf.ln(8)
        pdf.ln(5)

    # Safety Rules
    if safety_rules:
        pdf.set_font_size(14)
        pdf.set_fill_color(255, 235, 235)
        pdf.cell(0, 10, "Safety Rules Triggered", ln=True, fill=True)
        pdf.set_font_size(10)
        pdf.set_fill_color(255, 240, 240)

        for rule in safety_rules:
            severity = str(rule.get("severity", "warning")).upper()
            label = str(rule.get("label", "Unknown"))
            msg = str(rule.get("message_en", rule.get("message_ar", "")))
            pdf.cell(0, 7, f"[{severity}] {label}: {msg}", ln=True, fill=True)
        pdf.ln(5)

    # Diagnosis
    pdf.set_font_size(14)
    pdf.set_fill_color(232, 245, 233)
    pdf.cell(0, 10, "Diagnosis", ln=True, fill=True)
    pdf.set_font_size(11)

    problem = str(diagnosis.get("problem", "N/A"))
    reasoning = str(diagnosis.get("reasoning", "N/A"))
    fix = str(diagnosis.get("fix", "N/A"))
    confidence = str(diagnosis.get("confidence", "medium"))
    safety_flag = diagnosis.get("safety_flag", False)

    pdf.cell(30, 8, "Problem:")
    write_text(problem)

    pdf.cell(30, 8, "Reasoning:")
    write_text(reasoning)

    pdf.cell(30, 8, "Fix:")
    write_text(fix)

    pdf.cell(30, 8, "Confidence:")
    pdf.cell(0, 8, confidence.upper(), ln=True)
    pdf.ln(2)

    if safety_flag:
        pdf.set_fill_color(255, 235, 235)
        pdf.set_font_size(11)
        pdf.cell(0, 10, "SAFETY ALERT: This issue may be safety-critical. Do not delay inspection.", ln=True, fill=True)
        pdf.ln(5)

    # Footer
    pdf.ln(10)
    pdf.set_font_size(8)
    pdf.set_text_color(150, 150, 150)
    pdf.cell(0, 6, "Generated by OBD-II Diagnostic Agent | LangChain + MiMo v2.5", ln=True, align="C")
    pdf.cell(0, 6, "This report is for informational purposes only. Consult a professional mechanic for repairs.", ln=True, align="C")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    make_model = f"{make}_{model}".replace(" ", "_").replace("/", "_")
    filename = f"diagnosis_{make_model}_{timestamp}.pdf"
    output_path = REPORTS_DIR / filename

    pdf.output(str(output_path))

    return json.dumps({
        "success": True,
        "path": str(output_path),
        "filename": filename,
    })


@tool
def generate_report_pdf(
    vehicle_info_json: str,
    obd_data_json: str,
    predictions_json: str,
    safety_rules_json: str,
    diagnosis_json: str,
) -> str:
    """Generate a PDF diagnosis report with all diagnostic information.

    Args:
        vehicle_info_json: JSON string with vehicle info {make, model, year}
        obd_data_json: JSON string with OBD sensor values
        predictions_json: JSON string with model predictions [{label, confidence}]
        safety_rules_json: JSON string with safety rules triggered
        diagnosis_json: JSON string with diagnosis {problem, reasoning, fix, confidence, safety_flag}

    Returns:
        JSON string with {success, path, filename} or {error}
    """
    try:
        vehicle_info = json.loads(vehicle_info_json)
    except json.JSONDecodeError:
        vehicle_info = {}

    try:
        obd_data = json.loads(obd_data_json)
    except json.JSONDecodeError:
        obd_data = {}

    try:
        predictions = json.loads(predictions_json)
    except json.JSONDecodeError:
        predictions = []

    try:
        safety_rules = json.loads(safety_rules_json)
    except json.JSONDecodeError:
        safety_rules = []

    try:
        diagnosis = json.loads(diagnosis_json)
    except json.JSONDecodeError:
        diagnosis = {}

    result = generate_diagnosis_report(
        vehicle_info=vehicle_info,
        obd_data=obd_data,
        predictions=predictions,
        safety_rules=safety_rules,
        diagnosis=diagnosis,
    )

    return result
