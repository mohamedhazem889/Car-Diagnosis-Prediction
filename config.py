import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
FALLBACK_KB_PATH = DATA_DIR / "fallback_dtc_kb.json"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "mimi-2.5")

RAG_REPO_PATH = os.getenv("RAG_REPO_PATH", "")

_fusion_model_raw = os.getenv("FUSION_MODEL_PATH", "")
FUSION_MODEL_PATH = str(PROJECT_ROOT / _fusion_model_raw) if _fusion_model_raw and not Path(_fusion_model_raw).is_absolute() else _fusion_model_raw
FUSION_METADATA_PATH = os.getenv("FUSION_METADATA_PATH", "")

OBD_FEATURES = [
    "rpm", "engine_temp", "battery_volt", "oil_pressure",
    "speed", "throttle", "misfire_count", "alternator_out",
    "brake_pressure", "wheel_speed_diff", "steering_load",
    "ac_comp_load", "oil_temp", "engine_load", "spark_timing",
    "charging_rate", "hydraulic_pres", "abs_status",
]

LABEL_NAMES = [
    "normal", "engine_misfire", "battery_fault", "oil_pressure_fault",
    "brake_fault", "steering_fault", "overheating",
]

MAX_AGENT_TURNS = 10
TEMPERATURE = 0.3
