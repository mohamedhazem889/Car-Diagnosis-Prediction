import json
from pathlib import Path
from langchain.tools import tool
from config import FALLBACK_KB_PATH

_arabic_kb_cache = None


def _load_fallback_kb() -> dict:
    if FALLBACK_KB_PATH.exists():
        with open(FALLBACK_KB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _load_arabic_kb() -> dict:
    global _arabic_kb_cache
    if _arabic_kb_cache is not None:
        return _arabic_kb_cache

    arabic_path = Path(__file__).parent.parent / "data" / "dtc_arabic.json"
    if arabic_path.exists():
        with open(arabic_path, "r", encoding="utf-8") as f:
            _arabic_kb_cache = json.load(f)
            return _arabic_kb_cache

    _arabic_kb_cache = {}
    return _arabic_kb_cache


def _load_rag_kb() -> dict:
    rag_path = Path(__file__).parent.parent / "rag" / "data" / "comprehensive_dtc_kb.json"
    if rag_path.exists():
        with open(rag_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@tool
def analyze_dtc_code(dtc_code: str) -> str:
    """Analyze a specific OBD-II Diagnostic Trouble Code (DTC).
    Returns detailed information about what the code means, symptoms,
    causes, and recommended repairs in both English and Arabic.

    Args:
        dtc_code: The DTC code to analyze (e.g., 'P0301', 'C0035', 'B0001')

    Returns:
        JSON string with DTC analysis {title, title_ar, symptoms, symptoms_ar, causes, causes_ar, repairs, repairs_ar, related_codes}
    """
    kb = _load_fallback_kb()
    rag_kb = _load_rag_kb()
    arabic_kb = _load_arabic_kb()
    code = dtc_code.strip().upper()

    entry = None

    # Load from RAG KB first (has drive safety data)
    if code in rag_kb:
        entry = rag_kb[code].copy()
    elif code in kb:
        entry = kb[code].copy()
    else:
        for k in rag_kb:
            if code.startswith(k) or k.startswith(code):
                entry = rag_kb[k].copy()
                entry["note"] = f"Partial match for {code}"
                break

        if not entry:
            for k in kb:
                if code.startswith(k) or k.startswith(code):
                    entry = kb[k].copy()
                    entry["note"] = f"Partial match for {code}"
                    break

    if entry:
        entry["found"] = True
        entry["dtc_code"] = code

        # Merge Arabic descriptions
        if code in arabic_kb:
            ar = arabic_kb[code]
            entry["title_ar"] = ar.get("title_ar", "")
            entry["description_ar"] = ar.get("description_ar", "")
            entry["symptoms_ar"] = ar.get("symptoms_ar", [])
            entry["causes_ar"] = ar.get("causes_ar", [])
            entry["repairs_ar"] = ar.get("repairs_ar", [])

        # Ensure drive safety data is present
        if "can_drive" not in entry and code in kb:
            fallback_entry = kb[code]
            entry["can_drive"] = fallback_entry.get("can_drive")
            entry["drive_caution"] = fallback_entry.get("drive_caution", "")

        all_codes = list(set(list(kb.keys()) + list(rag_kb.keys())))
        prefix = code[:3]
        related = [k for k in all_codes if k.startswith(prefix) and k != code and not k.startswith("CATEGORY::") and not k.startswith("VEHICLE:")]
        entry["related_codes"] = related[:5]

        return json.dumps(entry, ensure_ascii=False, indent=2)

    all_codes = list(set(list(kb.keys()) + list(rag_kb.keys())))
    prefix = code[:3] if len(code) >= 3 else code
    similar = [k for k in all_codes if k.startswith(prefix) and not k.startswith("CATEGORY::") and not k.startswith("VEHICLE:")]

    if similar:
        return json.dumps({
            "found": False,
            "dtc_code": code,
            "message": f"DTC {code} not found in knowledge base",
            "message_ar": f"الكود {code} غير موجود في قاعدة المعرفة",
            "similar_codes": similar[:5],
            "suggestion": f"Try analyzing one of these similar codes: {', '.join(similar[:3])}",
        }, ensure_ascii=False, indent=2)

    return json.dumps({
        "found": False,
        "dtc_code": code,
        "message": f"DTC {code} not found in knowledge base",
        "message_ar": f"الكود {code} غير موجود في قاعدة المعرفة",
        "similar_codes": [],
        "suggestion": "This code is not in our database. Consult a professional mechanic.",
    }, ensure_ascii=False, indent=2)
