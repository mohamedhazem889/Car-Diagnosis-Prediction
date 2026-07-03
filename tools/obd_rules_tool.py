import json
from langchain.tools import tool

SAFETY_RULES = [
    {
        "id": "battery_low",
        "condition": lambda v: v.get("battery_volt", 12.6) < 11.5,
        "label": "Battery Voltage Critical",
        "message_ar": "جهد البطارية منخفض ({value}V) — ده ممكن يسبب مشاكل في التشغيل والشحن",
        "message_en": "Battery voltage is critically low ({value}V) — may cause starting and charging issues",
        "severity": "critical",
        "fault_category": "battery_fault",
    },
    {
        "id": "battery_warning",
        "condition": lambda v: 11.5 <= v.get("battery_volt", 12.6) < 12.0,
        "label": "Battery Voltage Low",
        "message_ar": "جهد البطارية منخفض ({value}V) — محتاجة فحص",
        "message_en": "Battery voltage is low ({value}V) — needs inspection",
        "severity": "warning",
        "fault_category": "battery_fault",
    },
    {
        "id": "overheating",
        "condition": lambda v: v.get("engine_temp", 90) > 120,
        "label": "Engine Overheating",
        "message_ar": "حرارة المحرك عالية جداً ({value}°C) — وقف العربية فوراً!",
        "message_en": "Engine temperature is critically high ({value}°C) — stop the vehicle immediately!",
        "severity": "critical",
        "fault_category": "overheating",
    },
    {
        "id": "temp_warning",
        "condition": lambda v: 110 < v.get("engine_temp", 90) <= 120,
        "label": "Engine Temperature High",
        "message_ar": "حرارة المحرك عالية ({value}°C) — خد بالك",
        "message_en": "Engine temperature is high ({value}°C) — monitor closely",
        "severity": "warning",
        "fault_category": "overheating",
    },
    {
        "id": "oil_pressure_critical",
        "condition": lambda v: v.get("oil_pressure", 35) < 15,
        "label": "Oil Pressure Critical",
        "message_ar": "ضغط الزيت منخفض جداً ({value}) — ممكن يسبب تلف المحرك!",
        "message_en": "Oil pressure is critically low ({value}) — may cause engine damage!",
        "severity": "critical",
        "fault_category": "oil_pressure_fault",
    },
    {
        "id": "brake_pressure_low",
        "condition": lambda v: v.get("brake_pressure", 0) < 10 and v.get("speed", 0) > 0,
        "label": "Brake Pressure Low",
        "message_ar": "ضغط الفرامل منخفض ({value}) — خطر أمان!",
        "message_en": "Brake pressure is low ({value}) — safety hazard!",
        "severity": "critical",
        "fault_category": "brake_fault",
    },
    {
        "id": "high_misfire",
        "condition": lambda v: v.get("misfire_count", 0) > 10,
        "label": "High Misfire Count",
        "message_ar": "عدد مرات التعثر عالي ({value}) — المحرك محتاج فحص فوراً",
        "message_en": "High misfire count ({value}) — engine needs immediate inspection",
        "severity": "warning",
        "fault_category": "engine_misfire",
    },
    {
        "id": "alternator_low",
        "condition": lambda v: v.get("alternator_out", 14) < 13.0,
        "label": "Alternator Output Low",
        "message_ar": "خروج الدينامو منخفض ({value}V) — البطارية مش بتتشحن كويس",
        "message_en": "Alternator output is low ({value}V) — battery may not be charging properly",
        "severity": "warning",
        "fault_category": "charging_fault",
    },
    {
        "id": "oil_temp_high",
        "condition": lambda v: v.get("oil_temp", 95) > 130,
        "label": "Oil Temperature High",
        "message_ar": "حرارة الزيت عالية ({value}°C) — ممكن يأثر على المحرك",
        "message_en": "Oil temperature is high ({value}°C) — may affect engine lubrication",
        "severity": "warning",
        "fault_category": "oil_pressure_fault",
    },
]


@tool
def check_obd_safety_rules(obd_data_json: str) -> str:
    """Check OBD sensor data against safety rules and thresholds.
    This ALWAYS runs regardless of model predictions. It catches critical
    safety issues like low battery voltage, overheating, low oil pressure.

    Args:
        obd_data_json: JSON string of OBD sensor values

    Returns:
        JSON string with triggered safety rules [{rule_id, label, severity, message, fault_category}]
    """
    try:
        obd_values = json.loads(obd_data_json)
    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid OBD data JSON"}, ensure_ascii=False)

    triggered = []
    for rule in SAFETY_RULES:
        try:
            if rule["condition"](obd_values):
                relevant_value = _get_relevant_value(obd_values, rule["id"])
                triggered.append({
                    "rule_id": rule["id"],
                    "label": rule["label"],
                    "severity": rule["severity"],
                    "fault_category": rule["fault_category"],
                    "message_ar": rule["message_ar"].format(value=relevant_value),
                    "message_en": rule["message_en"].format(value=relevant_value),
                    "source": "obd_rule",
                })
        except Exception:
            continue

    return json.dumps(triggered, ensure_ascii=False, indent=2)


def _get_relevant_value(obd_values: dict, rule_id: str) -> float:
    mapping = {
        "battery_low": "battery_volt",
        "battery_warning": "battery_volt",
        "overheating": "engine_temp",
        "temp_warning": "engine_temp",
        "oil_pressure_critical": "oil_pressure",
        "brake_pressure_low": "brake_pressure",
        "high_misfire": "misfire_count",
        "alternator_low": "alternator_out",
        "oil_temp_high": "oil_temp",
    }
    key = mapping.get(rule_id, "rpm")
    return obd_values.get(key, 0)
