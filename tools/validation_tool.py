import json
from langchain.tools import tool
from config import OBD_FEATURES

OBD_RANGES = {
    "rpm": {"min": 0, "max": 8000, "unit": "rpm", "label_ar": "سرعة الدوران", "label_en": "RPM"},
    "engine_temp": {"min": -40, "max": 150, "unit": "°C", "label_ar": "حرارة المحرك", "label_en": "Engine Temp"},
    "battery_volt": {"min": 6, "max": 16, "unit": "V", "label_ar": "جهد البطارية", "label_en": "Battery Voltage"},
    "oil_pressure": {"min": 0, "max": 100, "unit": "psi", "label_ar": "ضغط الزيت", "label_en": "Oil Pressure"},
    "speed": {"min": 0, "max": 300, "unit": "km/h", "label_ar": "السرعة", "label_en": "Speed"},
    "throttle": {"min": 0, "max": 100, "unit": "%", "label_ar": "دواسة البنزين", "label_en": "Throttle"},
    "misfire_count": {"min": 0, "max": 1000, "unit": "count", "label_ar": "عدد مرات التعثر", "label_en": "Misfire Count"},
    "alternator_out": {"min": 0, "max": 20, "unit": "V", "label_ar": "خروج الدينامو", "label_en": "Alternator Output"},
    "brake_pressure": {"min": 0, "max": 500, "unit": "psi", "label_ar": "ضغط الفرامل", "label_en": "Brake Pressure"},
    "wheel_speed_diff": {"min": 0, "max": 100, "unit": "km/h", "label_ar": "فرق سرعة العجل", "label_en": "Wheel Speed Diff"},
    "steering_load": {"min": 0, "max": 100, "unit": "%", "label_ar": "حمل المقود", "label_en": "Steering Load"},
    "ac_comp_load": {"min": 0, "max": 100, "unit": "%", "label_ar": "حمل التكييف", "label_en": "AC Compressor Load"},
    "oil_temp": {"min": -40, "max": 180, "unit": "°C", "label_ar": "حرارة الزيت", "label_en": "Oil Temp"},
    "engine_load": {"min": 0, "max": 100, "unit": "%", "label_ar": "حمل المحرك", "label_en": "Engine Load"},
    "spark_timing": {"min": -10, "max": 60, "unit": "°", "label_ar": "توقيت الشمعات", "label_en": "Spark Timing"},
    "charging_rate": {"min": 0, "max": 50, "unit": "A", "label_ar": "معدل الشحن", "label_en": "Charging Rate"},
    "hydraulic_pres": {"min": 0, "max": 500, "unit": "psi", "label_ar": "ضغط هيدروليكي", "label_en": "Hydraulic Pressure"},
    "abs_status": {"min": 0, "max": 1, "unit": "bool", "label_ar": "حالة ABS", "label_en": "ABS Status"},
}


def validate_obd_values(obd_values: dict) -> dict:
    """Validate OBD sensor values against physically possible ranges."""
    result = {
        "valid": True,
        "warnings": [],
        "errors": [],
        "corrected_values": {},
    }

    for feat in OBD_FEATURES:
        value = obd_values.get(feat, 0.0)
        range_info = OBD_RANGES.get(feat, {})
        min_val = range_info.get("min", 0)
        max_val = range_info.get("max", 1000)
        label_ar = range_info.get("label_ar", feat)
        label_en = range_info.get("label_en", feat)
        unit = range_info.get("unit", "")

        if value < min_val:
            result["errors"].append({
                "feature": feat,
                "label_ar": label_ar,
                "label_en": label_en,
                "value": value,
                "min": min_val,
                "max": max_val,
                "unit": unit,
                "message_ar": f"{label_ar}: القيمة {value} {unit} أقل من الحد الأدنى ({min_val} {unit})",
                "message_en": f"{label_en}: Value {value} {unit} is below minimum ({min_val} {unit})",
            })
            result["valid"] = False
            result["corrected_values"][feat] = min_val
        elif value > max_val:
            result["errors"].append({
                "feature": feat,
                "label_ar": label_ar,
                "label_en": label_en,
                "value": value,
                "min": min_val,
                "max": max_val,
                "unit": unit,
                "message_ar": f"{label_ar}: القيمة {value} {unit} أعلى من الحد الأقصى ({max_val} {unit})",
                "message_en": f"{label_en}: Value {value} {unit} is above maximum ({max_val} {unit})",
            })
            result["valid"] = False
            result["corrected_values"][feat] = max_val
        else:
            result["corrected_values"][feat] = value

    return result


@tool
def validate_obd_data(obd_data_json: str) -> str:
    """Validate OBD sensor values against physically possible ranges.
    Use this to check if the user-entered sensor values are realistic.

    Args:
        obd_data_json: JSON string of OBD sensor values

    Returns:
        JSON string with validation result {valid, warnings, errors, corrected_values}
    """
    try:
        obd_values = json.loads(obd_data_json)
    except json.JSONDecodeError:
        return json.dumps({"valid": False, "errors": [{"message_en": "Invalid JSON", "message_ar": "JSON غير صحيح"}]})

    result = validate_obd_values(obd_values)
    return json.dumps(result, ensure_ascii=False, indent=2)
