import json
import tempfile
import os
from pathlib import Path
from datetime import datetime

import streamlit as st

from config import OBD_FEATURES, LABEL_NAMES, OPENAI_API_KEY
from tools.fusion_model_tool import predict_fault as predict_fault_tool, _demo_predictions
from tools.obd_rules_tool import check_obd_safety_rules as check_rules_tool
from tools.vehicle_info_tool import _parse_vehicle_text
from agent import DiagnosticAgent

try:
    from streamlit_mic_recorder import mic_recorder
    MIC_AVAILABLE = True
except ImportError:
    MIC_AVAILABLE = False

st.set_page_config(
    page_title="OBD-II Diagnostic Agent",
    page_icon="🔧",
    layout="centered",
    initial_sidebar_state="collapsed",
)

if "theme" not in st.session_state:
    st.session_state.theme = "dark"

def get_theme_css():
    if st.session_state.theme == "dark":
        return """
        :root {
            --bg-primary: #0f172a;
            --bg-secondary: #1e293b;
            --bg-card: #1e293b;
            --bg-input: #334155;
            --accent: #3b82f6;
            --accent-hover: #2563eb;
            --accent-light: #60a5fa;
            --success: #22c55e;
            --warning: #f59e0b;
            --danger: #ef4444;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --border: #334155;
            --border-light: #475569;
            --header-bg: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            --card-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
        }
        """
    else:
        return """
        :root {
            --bg-primary: #f8fafc;
            --bg-secondary: #ffffff;
            --bg-card: #ffffff;
            --bg-input: #f1f5f9;
            --accent: #2563eb;
            --accent-hover: #1d4ed8;
            --accent-light: #3b82f6;
            --success: #16a34a;
            --warning: #d97706;
            --danger: #dc2626;
            --text-primary: #0f172a;
            --text-secondary: #475569;
            --text-muted: #94a3b8;
            --border: #e2e8f0;
            --border-light: #cbd5e1;
            --header-bg: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
            --card-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        }
        """

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

THEPLACEHOLDER

* { box-sizing: border-box; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--bg-secondary) 0%, var(--bg-primary) 100%) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] .stMarkdown h3 {
    color: var(--text-primary) !important;
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    margin-bottom: 0.5rem !important;
}

.sidebar-status {
    background: var(--bg-input);
    border-radius: 8px;
    padding: 1rem;
    margin-top: 0.5rem;
}

.status-item {
    display: flex;
    justify-content: space-between;
    padding: 0.25rem 0;
    font-size: 0.85rem;
}

.status-label {
    color: var(--text-muted);
}

.status-value {
    color: var(--text-primary);
    font-weight: 600;
}

.main .block-container {
    padding: 1.5rem 2rem 3rem 2rem !important;
    max-width: 900px !important;
}

.stApp {
    background: var(--bg-primary) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', -apple-system, sans-serif !important;
}

h1, h2, h3, h4, h5, h6 {
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 700 !important;
}

p, span, label, .stMarkdown, [data-testid="stMarkdownContainer"] {
    color: var(--text-secondary) !important;
    font-family: 'Inter', sans-serif !important;
}

[data-testid="stChatMessage"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 1rem 1.25rem !important;
    margin-bottom: 1rem !important;
    box-shadow: var(--card-shadow) !important;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] span,
[data-testid="stChatMessageContent"] {
    color: var(--text-primary) !important;
    font-size: 0.95rem !important;
    line-height: 1.7 !important;
}

[data-testid="stChatMessageAvatarUser"] {
    background: linear-gradient(135deg, var(--accent), #8b5cf6) !important;
}

[data-testid="stChatMessageAvatarAssistant"] {
    background: linear-gradient(135deg, var(--success), #06b6d4) !important;
}

[data-testid="stChatInput"] {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}

[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: var(--text-primary) !important;
    border: none !important;
    font-family: 'Inter', sans-serif !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: var(--text-muted) !important;
}

.stButton > button {
    background: linear-gradient(135deg, var(--accent), var(--accent-hover)) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.6rem 1.5rem !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    transition: all 0.2s ease !important;
}

.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.4) !important;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, var(--success), #16a34a) !important;
}

.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-secondary) !important;
    border-radius: 8px !important;
    padding: 4px !important;
    border: 1px solid var(--border) !important;
}

.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-muted) !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
}

.stTabs [aria-selected="true"] {
    background: var(--accent) !important;
    color: white !important;
}

.stNumberInput input, .stTextInput input {
    background: var(--bg-input) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}

.stNumberInput input:focus, .stTextInput input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.2) !important;
}

.stRadio label {
    background: var(--bg-input) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-secondary) !important;
}

.stRadio label:has(input:checked) {
    background: rgba(37, 99, 235, 0.1) !important;
    border-color: var(--accent) !important;
    color: var(--accent) !important;
}

.stProgress > div > div { background: var(--accent) !important; }
.stProgress > div { background: var(--bg-input) !important; }

hr { border-color: var(--border) !important; opacity: 0.3 !important; }

.header-container {
    text-align: center;
    padding: 1.5rem 0 1rem 0;
}

.header-title {
    font-size: 2.2rem;
    font-weight: 800;
    margin-bottom: 0.5rem;
    background: linear-gradient(135deg, var(--accent), #8b5cf6, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.header-subtitle {
    font-size: 1rem;
    color: var(--text-muted);
    margin-bottom: 1rem;
}

.controls-row {
    display: flex;
    justify-content: center;
    gap: 0.75rem;
    margin-bottom: 1rem;
    flex-wrap: wrap;
}

.status-badges {
    display: flex;
    justify-content: center;
    gap: 0.5rem;
    flex-wrap: wrap;
    margin-bottom: 1rem;
}

.badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.35rem 0.85rem;
    border-radius: 100px;
    font-size: 0.75rem;
    font-weight: 600;
    background: var(--bg-card);
    border: 1px solid var(--border);
    color: var(--text-secondary);
}

.badge-blue { border-color: rgba(59, 130, 246, 0.3); color: var(--accent-light); }
.badge-green { border-color: rgba(34, 197, 94, 0.3); color: var(--success); }
.badge-yellow { border-color: rgba(245, 158, 11, 0.3); color: var(--warning); }
.badge-red { border-color: rgba(239, 68, 68, 0.3); color: var(--danger); }

.fault-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 8px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
    transition: all 0.2s ease;
}

.fault-card:hover {
    border-color: var(--border-light);
    transform: translateX(2px);
}

.fault-card.critical { border-left-color: var(--danger); background: rgba(239,68,68,0.06); }
.fault-card.warning { border-left-color: var(--warning); background: rgba(245,158,11,0.06); }

.fault-title { font-weight: 700; font-size: 0.95rem; color: var(--text-primary); margin-bottom: 0.25rem; }
.fault-meta { color: var(--text-muted); font-size: 0.8rem; }

.diagnosis-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}

.diagnosis-section { margin-bottom: 1.25rem; }
.diagnosis-section:last-child { margin-bottom: 0; }

.diagnosis-label {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    margin-bottom: 0.4rem;
}

.diagnosis-value { font-size: 0.95rem; color: var(--text-primary); line-height: 1.6; }

.confidence-badge {
    display: inline-block;
    padding: 0.3rem 0.9rem;
    border-radius: 100px;
    font-size: 0.8rem;
    font-weight: 600;
}

.confidence-high { background: rgba(34,197,94,0.12); color: var(--success); border: 1px solid rgba(34,197,94,0.25); }
.confidence-medium { background: rgba(245,158,11,0.12); color: var(--warning); border: 1px solid rgba(245,158,11,0.25); }
.confidence-low { background: rgba(239,68,68,0.12); color: var(--danger); border: 1px solid rgba(239,68,68,0.25); }

.safety-alert {
    background: rgba(239,68,68,0.08);
    border: 1px solid rgba(239,68,68,0.25);
    border-radius: 8px;
    padding: 1rem;
    margin-top: 1rem;
    display: flex;
    align-items: center;
    gap: 0.75rem;
}

.safety-alert-icon { font-size: 1.3rem; }
.safety-alert-text { color: var(--danger); font-weight: 500; font-size: 0.9rem; }

.investigation-log {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem;
    margin-top: 0.5rem;
}

.log-entry {
    padding: 0.4rem 0;
    border-bottom: 1px solid var(--border);
    font-size: 0.8rem;
    color: var(--text-secondary);
}

.log-entry:last-child { border-bottom: none; }
.log-tool { color: var(--accent-light); font-weight: 600; }

.info-box {
    background: rgba(59,130,246,0.08);
    border: 1px solid rgba(59,130,246,0.2);
    border-radius: 8px;
    padding: 0.75rem;
    margin-bottom: 1rem;
}

.info-text { color: var(--accent-light); font-size: 0.85rem; }

.footer {
    text-align: center;
    padding: 1.5rem 0 0.5rem 0;
    color: var(--text-muted);
    font-size: 0.75rem;
}

.footer a { color: var(--accent-light); text-decoration: none; }

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}

.fade-in { animation: fadeIn 0.3s ease-out; }

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

.pulse { animation: pulse 2s infinite; }

[data-testid="stFileUploader"] {
    background: var(--bg-input) !important;
    border: 2px dashed var(--border) !important;
    border-radius: 12px !important;
}

[data-testid="stFileUploader"]:hover { border-color: var(--accent) !important; }
</style>
""".replace("THEPLACEHOLDER", get_theme_css())

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def t(ar: str, en: str) -> str:
    return ar if st.session_state.get("language", "ar") == "ar" else en


def add_msg(role: str, content: str, widget: str = None, widget_data: dict = None):
    st.session_state.chat_history.append({
        "role": role,
        "content": content,
        "widget": widget,
        "widget_data": widget_data or {},
        "time": datetime.now().strftime("%H:%M"),
    })


def _parse_diagnosis(output: str, lang: str) -> dict:
    import re
    diag = {
        "problem": "",
        "reasoning": "",
        "fix": "",
        "confidence": "medium",
        "safety_flag": False,
        "can_drive": None,
        "drive_caution": "",
        "cost_estimate": "",
        "health_score": "",
        "raw_output": output,
    }

    lines = output.split("\n")
    current_key = None
    buffer = {}

    for line in lines:
        ll = line.lower().strip()
        if any(k in ll for k in ["المشكلة:", "problem:"]):
            current_key = "problem"
            val = line.split(":", 1)[-1].strip()
            if val and len(val) > 2:
                buffer["problem"] = val
        elif any(k in ll for k in ["السبب:", "reasoning:", "السبب التقني:"]):
            current_key = "reasoning"
            val = line.split(":", 1)[-1].strip()
            if val and len(val) > 2:
                buffer["reasoning"] = val
        elif any(k in ll for k in ["الحل:", "fix:", "الحل المقترح:", "recommended fix:"]):
            current_key = "fix"
            val = line.split(":", 1)[-1].strip()
            if val and len(val) > 2:
                buffer["fix"] = val
        elif any(k in ll for k in ["الثقة:", "confidence:"]):
            current_key = None
            val = line.split(":", 1)[-1].strip().lower()
            if any(k in val for k in ["عالية", "high"]):
                diag["confidence"] = "high"
            elif any(k in val for k in ["منخفضة", "low"]):
                diag["confidence"] = "low"
            else:
                diag["confidence"] = "medium"
        elif any(k in ll for k in ["السلامة:", "safety:"]):
            current_key = "safety"
            val = line.split(":", 1)[-1].strip()
            if val:
                buffer["safety"] = val
                diag["safety_flag"] = True
        elif any(k in ll for k in ["تحذير أمان", "safety alert", "⚠️"]):
            diag["safety_flag"] = True
        elif any(k in ll for k in ["التكلفة:", "cost:", "estimated cost:"]):
            current_key = "cost"
            val = line.split(":", 1)[-1].strip()
            if val:
                diag["cost_estimate"] = val
        elif any(k in ll for k in ["الصحة:", "health:"]):
            current_key = "health"
            val = line.split(":", 1)[-1].strip()
            if val:
                diag["health_score"] = val
        elif any(k in ll for k in ["يقدر يسوق", "can drive"]):
            if any(k in ll for k in ["لا", "no", "⚠️", "لا ينصح", "do not"]):
                diag["can_drive"] = False
            else:
                diag["can_drive"] = True
        elif current_key and line.strip() and not line.strip().startswith("|") and not line.strip().startswith("-"):
            if current_key in buffer:
                buffer[current_key] += " " + line.strip()
            else:
                buffer[current_key] = line.strip()

    diag["problem"] = buffer.get("problem", "")
    diag["reasoning"] = buffer.get("reasoning", "")
    diag["fix"] = buffer.get("fix", "")
    if "safety" in buffer:
        diag["drive_caution"] = buffer["safety"]

    if not diag["problem"]:
        for line in lines:
            line = line.strip()
            if line and len(line) > 15 and not line.startswith("#") and not line.startswith("|") and not line.startswith("-"):
                diag["problem"] = line[:200]
                break
    if not diag["problem"]:
        diag["problem"] = output[:200] if output else t("لم يتم تحديد المشكلة", "Problem not specified")

    return diag


DEFAULTS = {
    "phase": "greeting", "language": "ar", "chat_history": [],
    "vehicle_info": {}, "audio_path": None, "obd_values": {},
    "model_predictions": [], "safety_rules": [],
    "agent_chat_history": [], "final_diagnosis": None,
    "agent_raw_output": None,
    "_greeted": False, "pending_question": None,
    "chat_mode": False, "chat_agent": None,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


phase = st.session_state.phase

phase_labels = {
    "greeting": t("➿ بدء المحادثة", "Start Chat"),
    "collecting_audio": t("🎙️ تسجيل الصوت", "Audio Input"),
    "collecting_obd": t("📊 بيانات الحساسات", "Sensor Data"),
    "running_diagnosis": t("⚙️ جاري التشخيص", "Diagnosing"),
    "agent_running": t("🤖 الوكيل يحقق", "Agent Active"),
    "ask_driver": t("🗣️ سؤال السواق", "Driver Question"),
    "done": t("✅ مكتمل", "Complete"),
    "chat_mode": t("💬 محادثة مع الوكيل", "Chat with Agent"),
}

st.markdown(f"""
<div class="header-container">
    <div class="header-title">🔧 OBD-II Diagnostic Agent</div>
    <div class="header-subtitle">{t("وكيل ذكي بـ LangChain + MiMo v2.5", "Intelligent Agent powered by LangChain + MiMo v2.5")}</div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙️ " + t("الإعدادات", "Settings"))

    lang_options = ["ar", "en"]
    lang_labels = {"ar": "🇪🇬 عربي", "en": "🇺🇸 English"}
    current_idx = 0 if st.session_state.language == "ar" else 1
    new_lang = st.selectbox(
        t("اللغة", "Language"),
        options=lang_options,
        format_func=lambda x: lang_labels[x],
        index=current_idx,
        key="lang_sidebar",
    )
    if new_lang != st.session_state.language:
        st.session_state.language = new_lang
        st.rerun()

    st.markdown("---")

    theme_icon = "☀️" if st.session_state.theme == "dark" else "🌙"
    theme_label = t("وضع النهار", "Light Mode") if st.session_state.theme == "dark" else t("وضع الليل", "Dark Mode")
    if st.button(f"{theme_icon} {theme_label}", key="theme_sidebar", use_container_width=True):
        st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
        st.rerun()

    st.markdown("---")

    if st.button("🔄 " + t("جديد", "New"), key="new_sidebar", use_container_width=True):
        for k, v in DEFAULTS.items():
            st.session_state[k] = v
        st.rerun()

    st.markdown("---")
    st.markdown("### 📊 " + t("حالة النظام", "System Status"))

    st.markdown(f"""
    <div class="sidebar-status">
        <div class="status-item">
            <span class="status-label">{t('المرحلة', 'Phase')}</span>
            <span class="status-value">{phase_labels.get(phase, phase)}</span>
        </div>
        <div class="status-item">
            <span class="status-label">{t('التنبؤات', 'Predictions')}</span>
            <span class="status-value">{len(st.session_state.model_predictions)}</span>
        </div>
        <div class="status-item">
            <span class="status-label">{t('قواعد أمان', 'Safety')}</span>
            <span class="status-value">{len(st.session_state.safety_rules)}</span>
        </div>
        <div class="status-item">
            <span class="status-label">{t('الموديل', 'Model')}</span>
            <span class="status-value">MiMo v2.5</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📜 " + t("سجل التشخيصات", "Diagnosis History"))

    try:
        from history_db import get_history, get_statistics
        history = get_history(limit=5)
        stats = get_statistics()

        if stats.get("total_diagnoses", 0) > 0:
            st.markdown(f"**{t('الإجمالي', 'Total')}:** {stats['total_diagnoses']}")
            if stats.get("safety_alerts", 0) > 0:
                st.markdown(f"**{t('تنبيهات أمان', 'Safety Alerts')}:** {stats['safety_alerts']}")

            if history:
                for h in history:
                    ts = h.get("timestamp", "")[:10]
                    make = h.get("make", "")
                    model = h.get("model", "")
                    problem = h.get("problem", "N/A")[:40]
                    st.markdown(f"- {ts} | {make} {model} | {problem}...")
        else:
            st.markdown(t("لا يوجد سجل بعد", "No history yet"))
    except Exception:
        st.markdown(t("لا يوجد سجل بعد", "No history yet"))

    st.markdown("---")
    st.markdown(f"""
    <div style="text-align: center; padding: 1rem; color: #64748b; font-size: 0.75rem;">
        <div style="font-weight: 600; margin-bottom: 0.25rem;">OBD-II Diagnostic Agent</div>
        <div>LangChain + MiMo v2.5</div>
        <div style="margin-top: 0.5rem;">🎓 {t("مشروع تخرج", "Graduation Project")}</div>
    </div>
    """, unsafe_allow_html=True)

phase_labels = {
    "greeting": t("➿ بدء المحادثة", "Start Chat"),
    "collecting_audio": t("🎙️ تسجيل الصوت", "Audio Input"),
    "collecting_obd": t("📊 بيانات الحساسات", "Sensor Data"),
    "running_diagnosis": t("⚙️ جاري التشخيص", "Diagnosing"),
    "agent_running": t("🤖 الوكيل يحقق", "Agent Active"),
    "ask_driver": t("🗣️ سؤال السواق", "Driver Question"),
    "done": t("✅ مكتمل", "Complete"),
}

st.markdown(f"""
<div class="status-badges">
    <div class="badge badge-blue">{phase_labels.get(phase, phase)}</div>
    <div class="badge badge-green">{len(st.session_state.model_predictions)} {t("تنبؤات", "predictions")}</div>
    <div class="badge badge-yellow">{len(st.session_state.safety_rules)} {t("قواعد أمان", "safety")}</div>
    <div class="badge">MiMo v2.5</div>
</div>
""", unsafe_allow_html=True)

st.markdown("---")


if not st.session_state._greeted:
    add_msg("assistant", t(
        "أهلاً! 👋 أنا وكيل تشخيص السيارات. اختار **نوع العربية، الموديل، والسنة** من القوائم:",
        "Hey! 👋 I'm your car diagnostic agent. Select your **make, model, and year** from the dropdowns:",
    ))
    st.session_state._greeted = True

if phase == "greeting":
    with st.chat_message("assistant", avatar="🔧"):
        st.markdown(t("اختار معلومات العربية:", "Select vehicle information:"))

        from vehicle_db import get_all_makes, get_models_for_make, get_popular_makes, get_popular_makes_ar

        popular_makes = get_popular_makes()
        makes_ar = get_popular_makes_ar()

        make_options = popular_makes
        make_display = [f"{makes_ar.get(m, '')} ({m})" if makes_ar.get(m) else m for m in make_options]

        col1, col2, col3 = st.columns(3)

        with col1:
            selected_make_idx = st.selectbox(
                t("نوع العربية", "Vehicle Make"),
                options=range(len(make_options)),
                format_func=lambda i: make_display[i],
                key="vehicle_make_select",
            )
            selected_make = make_options[selected_make_idx]

        with col2:
            models = get_models_for_make(selected_make)
            model_names = [m["model_name"] for m in models]
            if not model_names:
                model_names = ["(No models found)"]

            selected_model_idx = st.selectbox(
                t("الموديل", "Model"),
                options=range(len(model_names)),
                format_func=lambda i: model_names[i],
                key="vehicle_model_select",
            )
            selected_model = model_names[selected_model_idx]

        with col3:
            current_year = datetime.now().year
            years = list(range(current_year, 1989, -1))
            selected_year = st.selectbox(
                t("السنة", "Year"),
                options=years,
                key="vehicle_year_select",
            )

        if st.button(t("✅ تأكيد العربية", "✅ Confirm Vehicle"), type="primary", use_container_width=True):
            st.session_state.vehicle_info = {
                "make": selected_make,
                "model": selected_model,
                "year": selected_year,
                "raw_text": f"{selected_make} {selected_model} {selected_year}",
            }
            confirm = f"{selected_make} {selected_model} ({selected_year})"
            add_msg("user", f"🚗 {confirm}")
            add_msg("assistant", t(f"تمام: **{confirm}**. دلوقتي محتاج صوت المحرك.", f"Got it: **{confirm}**. Now I need the engine audio."))
            st.session_state.phase = "collecting_audio"
            st.rerun()


def render_fault_card(r: dict):
    is_safety = r.get("source") == "obd_rule"
    severity = r.get("severity", "")
    card_class = "fault-card critical" if severity == "critical" else "fault-card warning" if severity == "warning" else "fault-card"
    tag = "⚠️ " + t("قاعدة أمان", "Safety Rule") if is_safety else "🤖 " + t("نتيجة الموديل", "Model Prediction")
    unc = f" · ±{r['uncertainty']:.3f}" if "uncertainty" in r and not is_safety else ""
    label = r.get("label", r.get("fault_category", "")).replace("_", " ").title()
    conf = r.get("confidence", "")
    st.markdown(f'<div class="{card_class} fade-in"><div class="fault-title">{label} — {conf}%</div><div class="fault-meta">{tag}{unc}</div></div>', unsafe_allow_html=True)


for i, msg in enumerate(st.session_state.chat_history):
    avatar = "🔧" if msg["role"] == "assistant" else "👤"
    with st.chat_message(msg["role"], avatar=avatar):
        content = msg["content"]
        if msg["role"] == "assistant" and ("<" in content or "class=" in content):
            st.markdown(content, unsafe_allow_html=True)
        else:
            st.markdown(content)
        if msg.get("widget") == "fault_predictions":
            for r in msg["widget_data"].get("predictions", []):
                render_fault_card(r)
        if msg.get("widget") == "safety_rules":
            for r in msg["widget_data"].get("rules", []):
                render_fault_card(r)


if phase == "collecting_audio":
    with st.chat_message("assistant", avatar="🔧"):
        st.markdown(t(
            "🎙️ تمام، محتاج **صوت المحرك**. ارفع ملف `.wav` أو سجل من المايك:",
            "🎙️ Got it. Upload a `.wav` or record from mic:",
        ))

        tab1, tab2 = st.tabs([t("📁 رفع ملف", "📁 Upload"), t("🎤 تسجيل", "🎤 Record")])
        audio_bytes = None

        with tab1:
            uploaded = st.file_uploader(t("ملف صوت المحرك", "Engine audio file"), type=["wav"], key="audio_upload")
            if uploaded:
                audio_bytes = uploaded.getvalue()
                st.audio(audio_bytes, format="audio/wav")

        with tab2:
            if MIC_AVAILABLE:
                rec = mic_recorder(start_prompt=t("⏺️ سجل", "⏺️ Record"), stop_prompt=t("⏹️ إيقاف", "⏹️ Stop"), format="wav", key="mic_rec")
                if rec and rec.get("bytes"):
                    audio_bytes = rec["bytes"]
                    st.audio(audio_bytes, format="audio/wav")
            else:
                st.warning(t("مكتبة streamlit-mic-recorder غير مثبتة", "streamlit-mic-recorder not installed"))

        if audio_bytes:
            if st.button(t("✅ تأكيد الصوت", "✅ Confirm Audio"), type="primary", use_container_width=True):
                tmp = Path(tempfile.mkdtemp())
                audio_path = tmp / "engine.wav"
                audio_path.write_bytes(audio_bytes)
                st.session_state.audio_path = str(audio_path)
                add_msg("user", t("🎙️ *(تم رفع صوت المحرك)*", "🎙️ *(engine audio provided)*"))
                add_msg("assistant", t("تمام، استلمت الصوت. 📊 آخر خطوة: بيانات الحساسات.", "Got the audio. 📊 Last step: sensor data."))
                st.session_state.phase = "collecting_obd"
                st.rerun()


elif phase == "collecting_obd":
    with st.chat_message("assistant", avatar="🔧"):
        st.markdown(t("📊 آخر حاجة: بيانات الحساسات. لو معرفش قيمة، سيبها زي ما هي:", "📊 Last thing: sensor data. Leave defaults if unknown:"))

        obd_defaults = {
            "rpm": 800.0, "engine_temp": 90.0, "battery_volt": 12.6, "oil_pressure": 35.0,
            "speed": 0.0, "throttle": 5.0, "misfire_count": 0.0, "alternator_out": 14.0,
            "brake_pressure": 0.0, "wheel_speed_diff": 0.0, "steering_load": 0.0,
            "ac_comp_load": 0.0, "oil_temp": 95.0, "engine_load": 10.0, "spark_timing": 10.0,
            "charging_rate": 1.0, "hydraulic_pres": 50.0, "abs_status": 0.0,
        }
        obd_labels = {
            "rpm": t("الدوران RPM", "RPM"), "engine_temp": t("حرارة المحرك °C", "Engine Temp °C"),
            "battery_volt": t("البطارية V", "Battery V"), "oil_pressure": t("ضغط الزيت", "Oil Pressure"),
            "speed": t("السرعة km/h", "Speed km/h"), "throttle": t("البنزين %", "Throttle %"),
            "misfire_count": t("التعثر", "Misfires"), "alternator_out": t("الدينامو V", "Alternator V"),
            "brake_pressure": t("الفرامل", "Brake Pressure"), "wheel_speed_diff": t("فرق العجل", "Wheel Diff"),
            "steering_load": t("المقود %", "Steering %"), "ac_comp_load": t("التكييف", "AC Load"),
            "oil_temp": t("حرارة الزيت °C", "Oil Temp °C"), "engine_load": t("حمل المحرك %", "Engine Load %"),
            "spark_timing": t("الشمعات", "Spark Timing"), "charging_rate": t("الشحن", "Charging Rate"),
            "hydraulic_pres": t("هيدروليكي", "Hydraulic"), "abs_status": t("ABS", "ABS"),
        }

        st.markdown(f'<div class="info-box"><span class="info-text">💡 {t("القيم الافتراضية معقولة — سيبها لو مش متأكد", "Default values are reasonable — leave if unsure")}</span></div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown(f"**{t('او اتصل بـ OBD-II adapter', 'Or connect to OBD-II adapter')}:**")

        obd_tab1, obd_tab2 = st.tabs([t("📝 إدخال يدوي", "📝 Manual Input"), t("🔌 اتصال OBD-II", "🔌 OBD-II Connection")])

        with obd_tab1:
            st.markdown(f"**{t('او ادخل كود DTC لو عندك', 'Or enter DTC code if you have one')}:**")

            dtc_input = st.text_input(t("كود DTC (مثلاً: P0301)", "DTC Code (e.g., P0301)"), key="dtc_manual_input", placeholder="P0301")
            if dtc_input and st.button(t("🔍 بحث عن الكود", "🔍 Lookup Code"), key="lookup_dtc"):
                if not any(c.isalpha() and len(dtc_input) >= 4 for c in dtc_input):
                    st.error(t("ادخل كود DTC صحيح (حرف + 4 أرقام)", "Enter valid DTC code (letter + 4 digits)"))
                else:
                    with st.spinner(t("ببحث...", "Searching...")):
                        from tools.dtc_analysis_tool import analyze_dtc_code as analyze_dtc
                        result = analyze_dtc.func(dtc_input.upper())
                        try:
                            data = json.loads(result)
                            if data.get("found"):
                                title = data.get("title", "")
                                title_ar = data.get("title_ar", "")
                                if title_ar:
                                    st.success(f"**{title_ar}**\n\n{title}")
                                else:
                                    st.success(f"**{title}**")

                                desc_ar = data.get("description_ar", "")
                                desc_en = data.get("description", "")
                                if desc_ar:
                                    st.write(desc_ar)
                                elif desc_en:
                                    st.write(desc_en)

                                symptoms_ar = data.get("symptoms_ar", [])
                                symptoms_en = data.get("symptoms", [])
                                if symptoms_ar:
                                    st.write(f"**{t('الأعراض', 'Symptoms')}:** {', '.join(symptoms_ar)}")
                                elif symptoms_en:
                                    st.write(f"**{t('الأعراض', 'Symptoms')}:** {', '.join(symptoms_en)}")

                                causes_ar = data.get("causes_ar", [])
                                causes_en = data.get("causes", [])
                                if causes_ar:
                                    st.write(f"**{t('الأسباب', 'Causes')}:** {', '.join(causes_ar)}")
                                elif causes_en:
                                    st.write(f"**{t('الأسباب', 'Causes')}:** {', '.join(causes_en)}")

                                repairs_ar = data.get("repairs_ar", [])
                                repairs_en = data.get("repairs", [])
                                if repairs_ar:
                                    st.write(f"**{t('الإصلاح', 'Repairs')}:** {', '.join(repairs_ar)}")
                                elif repairs_en:
                                    st.write(f"**{t('الإصلاح', 'Repairs')}:** {', '.join(repairs_en)}")
                            else:
                                st.warning(data.get("message", "Not found"))
                        except Exception as e:
                            st.error(f"Error: {e}")

        with obd_tab2:
            st.markdown(t(
                "اتصل بـ OBD-II adapter (ELM327) لقراءة البيانات مباشرة من العربية",
                "Connect to OBD-II adapter (ELM327) to read data directly from the vehicle"
            ))

            obd_port = st.text_input(
                t("منفذ الاتصال (اتركه فاضي للاكتشاف التلقائي)", "Connection port (leave empty for auto-detect)"),
                key="obd_port_input",
                placeholder="COM3 أو /dev/rfcomm0"
            )

            col_obd1, col_obd2 = st.columns(2)

            with col_obd1:
                if st.button(t("🔌 اتصال بالـ OBD", "🔌 Connect OBD"), use_container_width=True):
                    with st.spinner(t("جاري الاتصال...", "Connecting...")):
                        from tools.obd_bluetooth_tool import connect_obd_adapter
                        conn_result = connect_obd_adapter.func(obd_port)
                        try:
                            conn_data = json.loads(conn_result)
                            if conn_data.get("connected"):
                                st.success(t(f"تم الاتصال! المنفذ: {conn_data.get('port', 'N/A')}", f"Connected! Port: {conn_data.get('port', 'N/A')}"))
                            else:
                                st.error(conn_data.get("error", "Connection failed"))
                        except Exception as e:
                            st.error(f"Error: {e}")

            with col_obd2:
                if st.button(t("📊 قراءة الحساسات", "📊 Read Sensors"), use_container_width=True):
                    with st.spinner(t("جاري القراءة...", "Reading...")):
                        from tools.obd_bluetooth_tool import read_live_sensors
                        sensor_result = read_live_sensors.func(obd_port)
                        try:
                            sensor_data = json.loads(sensor_result)
                            if sensor_data.get("connected"):
                                sensors = sensor_data.get("sensors", {})
                                for key, value in sensors.items():
                                    if key in obd_values:
                                        obd_values[key] = float(value)
                                st.success(t(f"تم قراءة {sensor_data.get('sensor_count', 0)} حساس", f"Read {sensor_data.get('sensor_count', 0)} sensors"))
                                st.rerun()
                            else:
                                st.error(sensor_data.get("error", "Failed to read sensors"))
                        except Exception as e:
                            st.error(f"Error: {e}")

            if st.button(t("🔍 قراءة أكواد DTC من العربية", "🔍 Read DTC Codes from Vehicle"), use_container_width=True):
                with st.spinner(t("جاري القراءة...", "Reading...")):
                    from tools.obd_bluetooth_tool import read_vehicle_dtc_codes
                    dtc_result = read_vehicle_dtc_codes.func(obd_port)
                    try:
                        dtc_data = json.loads(dtc_result)
                        if dtc_data.get("dtc_codes"):
                            st.warning(t(f"تم العثور على {dtc_data['count']} كود DTC:", f"Found {dtc_data['count']} DTC codes:"))
                            for code_entry in dtc_data["dtc_codes"]:
                                st.write(f"- **{code_entry['code']}**: {code_entry['description']}")
                        else:
                            st.success(t("لم يتم العثور على أكواد DTC", "No DTC codes found"))
                    except Exception as e:
                        st.error(f"Error: {e}")

        st.markdown("---")

        cols = st.columns(3)
        obd_values = {}
        for i, feat in enumerate(OBD_FEATURES):
            with cols[i % 3]:
                obd_values[feat] = st.number_input(obd_labels.get(feat, feat), value=float(obd_defaults.get(feat, 0.0)), key=f"obd_{feat}", format="%.2f")

        if st.button(t("🔍 شخّص دلوقتي", "🔍 Diagnose Now"), type="primary", use_container_width=True):
            st.session_state.obd_values = obd_values
            add_msg("user", t("📊 *(تم إدخال بيانات الحساسات)*", "📊 *(sensor data provided)*"))
            st.session_state.phase = "running_diagnosis"
            st.rerun()


elif phase == "ask_driver":
    event = st.session_state.pending_question
    if event:
        with st.chat_message("assistant", avatar="🔧"):
            st.markdown(f"🗣️ {event['question']}")
            choice = st.radio(t("اختار:", "Choose:"), options=event["options"], key=f"ask_{len(st.session_state.chat_history)}")
            if st.button(t("➡️ تأكيد", "➡️ Confirm"), type="primary"):
                add_msg("user", choice)
                st.session_state.agent_chat_history.append({"role": "user", "content": choice})
                st.session_state.pending_question = None
                st.session_state.phase = "agent_running"
                st.rerun()


elif phase == "done":
    # Show the agent's conversational response
    agent_output = st.session_state.get("agent_raw_output", "")
    diag = st.session_state.get("final_diagnosis", {})

    with st.chat_message("assistant", avatar="🔧"):
        import html
        import re

        # Show the agent's full conversational response
        if agent_output:
            # Clean up any HTML tags the agent might have generated
            clean_output = re.sub(r'<[^>]+>', '', agent_output)
            st.markdown(clean_output)

        # Show structured diagnosis card if we have one
        if diag and diag.get("problem"):
            st.markdown("---")
            problem = html.escape(diag.get("problem", "—"))
            reasoning = html.escape(diag.get("reasoning", "—"))
            fix = html.escape(diag.get("fix", "—"))
            confidence = diag.get("confidence", "medium")
            conf_class = {"high": "confidence-high", "medium": "confidence-medium", "low": "confidence-low"}.get(confidence, "confidence-medium")
            conf_label = {"high": t("ثقة عالية", "High Confidence"), "medium": t("ثقة متوسطة", "Medium Confidence"), "low": t("ثقة منخفضة", "Low Confidence")}.get(confidence, confidence)

            diagnosis_html = f"""
            <div class="diagnosis-card fade-in">
                <div class="diagnosis-section">
                    <div class="diagnosis-label">🔧 {t('المشكلة', 'Problem')}</div>
                    <div class="diagnosis-value">{problem}</div>
                </div>
            """

            if reasoning and reasoning != "—":
                diagnosis_html += f"""
                <div class="diagnosis-section">
                    <div class="diagnosis-label">🧠 {t('السبب', 'Reasoning')}</div>
                    <div class="diagnosis-value">{reasoning}</div>
                </div>
                """

            if fix and fix != "—":
                diagnosis_html += f"""
                <div class="diagnosis-section">
                    <div class="diagnosis-label">✅ {t('الحل المقترح', 'Fix')}</div>
                    <div class="diagnosis-value">{fix}</div>
                </div>
                """

            if diag.get("cost_estimate"):
                diagnosis_html += f"""
                <div class="diagnosis-section">
                    <div class="diagnosis-label">💰 {t('التكلفة المقدرة', 'Estimated Cost')}</div>
                    <div class="diagnosis-value">{html.escape(diag['cost_estimate'])}</div>
                </div>
                """

            diagnosis_html += f"""
                <div style="margin-top: 1rem;"><span class="confidence-badge {conf_class}">🎯 {conf_label}</span></div>
            </div>
            """

            st.markdown(diagnosis_html, unsafe_allow_html=True)

        # Show drive safety
        can_drive = diag.get("can_drive")
        if can_drive is not None:
            if can_drive:
                st.markdown(f"""
                <div class="safety-alert fade-in" style="background: rgba(34,197,94,0.08); border-color: rgba(34,197,94,0.25);">
                    <div class="safety-alert-icon">✅</div>
                    <div class="safety-alert-text" style="color: var(--success);">{t("تقدر تسوق بحذر — بس راجع الميكانيكي بسرعة", "You can drive cautiously — but see a mechanic soon")}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="safety-alert fade-in">
                    <div class="safety-alert-icon">🚫</div>
                    <div class="safety-alert-text">{t("لا تقدر تسوق — خطر أمان! راجع ميكانيكي فوراً", "Do NOT drive — safety hazard! See a mechanic immediately")}</div>
                </div>
                """, unsafe_allow_html=True)

        if diag.get("drive_caution"):
            st.markdown(f"""
            <div class="info-box" style="background: rgba(245,158,11,0.08); border-color: rgba(245,158,11,0.2);">
                <span style="color: var(--warning); font-size: 0.85rem;">⚠️ {html.escape(diag['drive_caution'])}</span>
            </div>
            """, unsafe_allow_html=True)

        if diag.get("safety_flag") and can_drive is None:
            st.markdown(f'<div class="safety-alert fade-in"><div class="safety-alert-icon">⚠️</div><div class="safety-alert-text">{t("تنبيه أمان: متأخرش في الفحص", "Safety Alert: Don\'t delay inspection")}</div></div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            if st.button(t("📄 تحميل تقرير PDF", "📄 Download PDF Report"), type="primary", use_container_width=True):
                with st.spinner(t("جاري إنشاء التقرير...", "Generating report...")):
                    from tools.report_tool import generate_diagnosis_report
                    report_result = generate_diagnosis_report(
                        vehicle_info=st.session_state.vehicle_info,
                        obd_data=st.session_state.obd_values,
                        predictions=st.session_state.model_predictions,
                        safety_rules=st.session_state.safety_rules,
                        diagnosis=diag,
                    )
                    try:
                        report_data = json.loads(report_result)
                        if report_data.get("success"):
                            st.success(t(f"تم إنشاء التقرير: {report_data['filename']}", f"Report created: {report_data['filename']}"))
                            with open(report_data["path"], "rb") as f:
                                st.download_button(
                                    t("⬇️ تحميل التقرير", "⬇️ Download Report"),
                                    data=f,
                                    file_name=report_data["filename"],
                                    mime="application/pdf",
                                    use_container_width=True,
                                )
                        else:
                            st.error(report_data.get("error", "Failed to generate report"))
                    except Exception as e:
                        st.error(f"Error: {e}")

        with col2:
            if st.button(t("💾 حفظ في السجل", "💾 Save to History"), use_container_width=True):
                from history_db import save_diagnosis
                save_result = save_diagnosis(
                    vehicle_info=st.session_state.vehicle_info,
                    obd_data=st.session_state.obd_values,
                    predictions=st.session_state.model_predictions,
                    safety_rules=st.session_state.safety_rules,
                    diagnosis=diag,
                )
                if save_result.get("success"):
                    st.success(t(f"تم الحفظ: {save_result['message']}", f"Saved: {save_result['message']}"))

        st.markdown("---")
        st.markdown(f"### 💬 {t('عايز تسأل أكتر؟', 'Want to ask more?')}")
        st.markdown(t(
            "ممكن تتكلم مع الوكيل وتسأله عن أي حاجة تانية — زي تفاصيل أكتر عن العطل، أو احتمالات تانية، أو إزاي تصلحها بنفسك.",
            "You can chat with the agent and ask about anything else — more details about the fault, other possibilities, or how to fix it yourself.",
        ))

        if st.button(t("💬 ابدأ محادثة مع الوكيل", "💬 Start Chat with Agent"), type="primary", use_container_width=True):
            st.session_state.phase = "chat_mode"
            st.session_state.chat_agent = DiagnosticAgent(language=st.session_state.language)
            st.session_state.agent_chat_history = []
            add_msg("assistant", t(
                "أهلاً! 🎉 التشخيص خلص. لو عندك أي سؤال عن المشكلة أو الحل أو أي حاجة تانية، اسألني براحتك.",
                "Hi! 🎉 The diagnosis is complete. If you have any questions about the problem, the fix, or anything else, feel free to ask.",
            ))
            st.rerun()

        add_msg("assistant", t("خلصنا التشخيص! 🎉 ادوس \"جديد\" عشان تشخّص عربية تانية.", "Diagnosis complete! 🎉 Click \"New\" to diagnose another vehicle."))


if phase == "running_diagnosis":
    vehicle = st.session_state.vehicle_info
    obd_data = st.session_state.obd_values
    audio_path = st.session_state.audio_path

    st.markdown(f'<div style="text-align:center;padding:1.5rem;"><div class="pulse" style="font-size:2.5rem;margin-bottom:0.75rem;">🔧</div><h2>{t("جاري التشخيص...", "Diagnosing...")}</h2><p style="color:var(--text-muted)">{t("بتحليل البيانات وبحث في قاعدة المعرفة", "Analyzing data and searching knowledge base")}</p></div>', unsafe_allow_html=True)

    progress = st.progress(0, text=t("قواعد الأمان...", "Safety rules..."))

    progress.progress(5, text=t("التحقق من القيم...", "Validating values..."))
    from tools.validation_tool import validate_obd_values
    validation_result = validate_obd_values(obd_data)
    if not validation_result["valid"]:
        add_msg("assistant", t("⚠️ قيم غير واقعية:", "⚠️ Unrealistic values:"))
        for err in validation_result["errors"]:
            msg = err.get("message_ar", err.get("message_en", ""))
            add_msg("assistant", f"  - {msg}")

    progress.progress(15, text=t("قواعد الأمان...", "Checking safety rules..."))
    safety_json = check_rules_tool.func(json.dumps(obd_data))
    try:
        safety_rules = json.loads(safety_json)
    except json.JSONDecodeError:
        safety_rules = []
    st.session_state.safety_rules = safety_rules
    if safety_rules:
        add_msg("assistant", t("⚠️ قواعد أمان اتنشّلت:", "⚠️ Safety rules triggered:"), widget="safety_rules", widget_data={"rules": safety_rules})

    progress.progress(35, text=t("تحليل الصوت...", "Analyzing audio..."))
    if audio_path and Path(audio_path).exists():
        predictions_json = predict_fault_tool.func(audio_path, json.dumps(obd_data))
    else:
        predictions_json = json.dumps(_demo_predictions())
    try:
        predictions = json.loads(predictions_json)
    except json.JSONDecodeError:
        predictions = _demo_predictions()
    st.session_state.model_predictions = predictions

    progress.progress(55, text=t("النتايج جاهزة", "Results ready"))
    add_msg("assistant", t("✅ التحليل الأولي:", "✅ Initial Analysis:"), widget="fault_predictions", widget_data={"predictions": predictions})

    progress.progress(60, text=t("فحص الاستدعاءات...", "Checking recalls..."))
    if vehicle.get("make") and vehicle.get("model") and vehicle.get("year"):
        from tools.recall_tool import check_vehicle_recalls
        recall_json = check_vehicle_recalls.func(vehicle["make"], vehicle["model"], int(vehicle["year"]))
        try:
            recall_data = json.loads(recall_json)
            if recall_data.get("has_recalls"):
                recall_count = recall_data["total_recalls"]
                recall_msg = t(
                    f"⚠️ تم العثور على {recall_count} استدعاءات لـ {vehicle['year']} {vehicle['make']} {vehicle['model']}. راجعها مع الميكانيكي.",
                    f"⚠️ Found {recall_count} recalls for {vehicle['year']} {vehicle['make']} {vehicle['model']}. Review with your mechanic."
                )
                add_msg("assistant", recall_msg)
                if recall_data.get("recalls"):
                    for r in recall_data["recalls"][:3]:
                        add_msg("assistant", f"  - **{r.get('component', 'N/A')}**: {r.get('summary', '')[:100]}...")
        except Exception:
            pass

    progress.progress(70, text=t("الوكيل بيحقق...", "Agent investigating..."))
    add_msg("assistant", t("🤖 الوكيل هيبتدي يحقق في كل عطل...", "🤖 Agent will now investigate each fault..."))

    st.session_state.phase = "agent_running"
    st.session_state.agent_chat_history = []
    progress.progress(100)
    st.rerun()


if phase == "agent_running":
    vehicle = st.session_state.vehicle_info
    predictions = st.session_state.model_predictions
    safety_rules = st.session_state.safety_rules
    obd_data = st.session_state.obd_values

    with st.spinner(t("الوكيل بيفكر...", "Agent thinking...")):
        try:
            agent = DiagnosticAgent(language=st.session_state.language)

            context_parts = []
            if vehicle:
                make = vehicle.get('make', '')
                model = vehicle.get('model', '')
                year = vehicle.get('year', '')
                context_parts.append(f"Vehicle: {make} {model} ({year})")
                context_parts.append(f"IMPORTANT: When using search_knowledge_base, always pass vehicle_make='{make}' and vehicle_model='{model}' to get vehicle-specific information.")
            if predictions:
                pred_lines = [f"  - {p['label']}: {p['confidence']}% ({p.get('source', 'model')})" for p in predictions]
                context_parts.append(f"Model Predictions:\n" + "\n".join(pred_lines))
            if obd_data:
                context_parts.append(f"OBD Sensor Data: {json.dumps(obd_data)}")
            if safety_rules:
                rule_lines = [f"  - [{r.get('severity', '')}] {r.get('label', '')}" for r in safety_rules]
                context_parts.append(f"Safety Rules Triggered:\n" + "\n".join(rule_lines))

            context = "\n\n".join(context_parts)
            instruction = t(
                "\n\nحلل البيانات دي. ابحث في قاعدة المعرفة عن كل عطل (استخدم vehicle_make و vehicle_model). اشرح النتايج بوضوح ولو فيه أكتر من احتمال اشرحهم كلهم.",
                "\n\nAnalyze this data. Search knowledge base for each fault (use vehicle_make and vehicle_model). Explain the results clearly and if there are multiple possibilities, explain them all.",
            )

            result = agent.run(context + instruction, st.session_state.agent_chat_history)
            output = result.get("output", "")
            steps = result.get("intermediate_steps", [])

            if steps:
                log_parts = [f"<div class='log-entry'><span class='log-tool'>{s['tool']}</span>: {s['output'][:100]}...</div>" for s in steps]
                log_html = "".join(log_parts)
                add_msg("assistant", f'<div class="investigation-log"><div style="font-weight:600;margin-bottom:0.5rem;color:var(--accent-light)">📋 {t("سجل التحقيق", "Investigation Log")}</div>{log_html}</div>')

            # Store the raw agent output for display
            st.session_state.agent_raw_output = output

            diagnosis = _parse_diagnosis(output, st.session_state.language)
            st.session_state.final_diagnosis = diagnosis
            st.session_state.phase = "done"

        except Exception as e:
            add_msg("assistant", t(f"حصل خطأ: {e}", f"Error: {e}"))
            st.session_state.phase = "done"

    st.rerun()


# Chat Mode - Continue conversation with agent
if phase == "chat_mode":
    chat_agent = st.session_state.get("chat_agent")
    if not chat_agent:
        chat_agent = DiagnosticAgent(language=st.session_state.language)
        st.session_state.chat_agent = chat_agent

    # Chat input
    chat_placeholder = t(
        "اسأل عن أي حاجة — مثلاً: إزاي أصلحها بنفسي؟ أو إيه الاحتمالات التانية؟",
        "Ask anything — e.g.: How do I fix it myself? Or what are other possibilities?",
    )
    user_question = st.chat_input(chat_placeholder)

    if user_question:
        add_msg("user", user_question)

        # Build context for the agent
        context_parts = []
        vehicle = st.session_state.vehicle_info
        if vehicle:
            context_parts.append(f"Vehicle: {vehicle.get('make', '')} {vehicle.get('model', '')} ({vehicle.get('year', '')})")

        diag = st.session_state.get("final_diagnosis", {})
        if diag:
            context_parts.append(f"Previous diagnosis: {diag.get('problem', 'N/A')}")

        predictions = st.session_state.model_predictions
        if predictions:
            pred_lines = [f"  - {p['label']}: {p['confidence']}%" for p in predictions]
            context_parts.append(f"Model predictions:\n" + "\n".join(pred_lines))

        obd_data = st.session_state.obd_values
        if obd_data:
            context_parts.append(f"OBD data: {json.dumps(obd_data)}")

        context = "\n\n".join(context_parts)
        full_input = f"{context}\n\nUser question: {user_question}"

        with st.spinner(t("بفكر...", "Thinking...")):
            try:
                result = chat_agent.run(full_input, st.session_state.agent_chat_history)
                output = result.get("output", t("مش قادر أجاوب دلوقتي", "Can't answer right now"))

                st.session_state.agent_chat_history.append({"role": "user", "content": user_question})
                st.session_state.agent_chat_history.append({"role": "assistant", "content": output})

                add_msg("assistant", output)
            except Exception as e:
                add_msg("assistant", t(f"حصل خطأ: {e}", f"Error: {e}"))

        st.rerun()


st.markdown("---")

st.markdown(f"""
<div class="footer">
    <div>OBD-II Diagnostic Agent · LangChain + MiMo v2.5</div>
    <div style="margin-top:0.25rem;">🎓 {t("مشروع تخرج", "Graduation Project")}</div>
</div>
""", unsafe_allow_html=True)
