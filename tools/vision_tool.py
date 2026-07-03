import json
import base64
from pathlib import Path
from langchain.tools import tool
from config import OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL, OBD_FEATURES


def _encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _call_vision_llm(image_base64: str, prompt: str) -> str:
    import requests

    url = f"{OPENAI_BASE_URL}/chat/completions"

    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": OPENAI_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}",
                        },
                    },
                ],
            }
        ],
        "max_tokens": 1000,
        "temperature": 0.1,
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]
    except Exception as e:
        error_msg = str(e)
        if "image" in error_msg.lower() or "vision" in error_msg.lower():
            return json.dumps({
                "error": "VISION_NOT_SUPPORTED",
                "message": "This model does not support image input. Please enter values manually or use an OBD-II adapter.",
                "message_ar": "النموذج لا يدعم إدخال الصور. الرجاء إدخال القيم يدوياً أو استخدام محول OBD-II.",
            })
        return json.dumps({"error": error_msg})


OBD_SCANNER_PROMPT = """Analyze this OBD scanner/diagnostic tool image. Extract ALL sensor readings visible.

Return ONLY a valid JSON object with these fields (use null if not visible):
{
    "rpm": <number>,
    "engine_temp": <number in celsius>,
    "battery_volt": <number>,
    "oil_pressure": <number>,
    "speed": <number in km/h>,
    "throttle": <number percentage>,
    "misfire_count": <number>,
    "alternator_out": <number>,
    "brake_pressure": <number>,
    "wheel_speed_diff": <number>,
    "steering_load": <number>,
    "ac_comp_load": <number>,
    "oil_temp": <number>,
    "engine_load": <number percentage>,
    "spark_timing": <number>,
    "charging_rate": <number>,
    "hydraulic_pres": <number>,
    "abs_status": <0 or 1>,
    "dtc_codes": ["list of DTC codes if visible"],
    "warning_lights": ["list of warning lights if visible"],
    "extracted_text": "any other relevant text from the image"
}

Return ONLY the JSON, no explanations."""

DASHBOARD_PROMPT = """Analyze this car dashboard/instrument cluster image. Identify all warning lights, gauges, and any error codes visible.

Return ONLY a valid JSON object:
{
    "warning_lights": ["list of visible warning lights like check_engine, oil_pressure, battery, abs, temperature, etc."],
    "dtc_codes": ["list of DTC/error codes if visible on any display"],
    "gauges": {
        "rpm": <number if tachometer visible>,
        "speed": <number if speedometer visible>,
        "engine_temp": <number if temperature gauge visible>,
        "fuel_level": <number percentage if fuel gauge visible>
    },
    "dashboard_text": "any text visible on the dashboard",
    "issues_detected": ["list of potential issues based on warning lights"]
}

Return ONLY the JSON, no explanations."""


@tool
def extract_obd_from_image(image_path: str, image_type: str = "obd_scanner") -> str:
    """Extract OBD sensor readings from an image using Vision LLM.
    NOTE: MiMo v2.5 does NOT support image input. This tool will return an error
    asking the user to enter values manually or use an OBD-II adapter.

    Args:
        image_path: Path to the image file (jpg, png, etc.)
        image_type: Type of image - 'obd_scanner' for OBD diagnostic tool, 'dashboard' for car dashboard

    Returns:
        JSON string with extracted sensor values, DTC codes, and warning lights
    """
    return json.dumps({
        "error": "VISION_NOT_SUPPORTED",
        "message": "MiMo v2.5 does not support image input. Please enter sensor values manually or connect an OBD-II adapter.",
        "message_ar": "MiMo v2.5 لا يدعم إدخال الصور. الرجاء إدخال قيم الحساسات يدوياً أو الاتصال بمحول OBD-II.",
        "alternatives": [
            "Enter sensor values manually in the input fields",
            "Connect an OBD-II Bluetooth adapter (ELM327)",
            "Enter DTC codes manually if you have them",
        ],
    }, ensure_ascii=False, indent=2)


@tool
def update_obd_from_image(image_path: str, image_type: str = "obd_scanner") -> str:
    """Extract OBD data from image and return values ready to update the sensor inputs.
    NOTE: MiMo v2.5 does NOT support image input. This tool will return an error.

    Args:
        image_path: Path to the image file
        image_type: 'obd_scanner' or 'dashboard'

    Returns:
        JSON string with OBD values ready to be used as sensor inputs
    """
    return json.dumps({
        "error": "VISION_NOT_SUPPORTED",
        "message": "MiMo v2.5 does not support image input. Please enter sensor values manually or connect an OBD-II adapter.",
        "message_ar": "MiMo v2.5 لا يدعم إدخال الصور. الرجاء إدخال قيم الحساسات يدوياً أو الاتصال بمحول OBD-II.",
    }, ensure_ascii=False, indent=2)
