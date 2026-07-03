import json
from pathlib import Path
from langchain.tools import tool
from config import FALLBACK_KB_PATH, RAG_REPO_PATH


_kb_cache = None


def _load_fallback_kb() -> dict:
    global _kb_cache
    if _kb_cache is not None:
        return _kb_cache

    kb = {}

    rag_kb_path = Path(__file__).parent.parent / "rag" / "data" / "comprehensive_dtc_kb.json"
    if rag_kb_path.exists():
        with open(rag_kb_path, "r", encoding="utf-8") as f:
            kb.update(json.load(f))

    if FALLBACK_KB_PATH.exists():
        with open(FALLBACK_KB_PATH, "r", encoding="utf-8") as f:
            fallback = json.load(f)
            for code, entry in fallback.items():
                if code not in kb:
                    kb[code] = entry

    _kb_cache = kb
    return kb


def _try_real_rag(fault_label: str, dtc_code: str, repo_path: str):
    if not repo_path:
        return None
    try:
        import sys
        sys.path.insert(0, repo_path)
        from llm.retriever import Retriever

        retriever = Retriever()
        if dtc_code:
            results = retriever.retrieve_for_dtc(dtc_code, n_results=5)
        else:
            results = retriever.retrieve_for_symptoms(
                [fault_label.replace("_", " ")], n_results=5
            )

        context = retriever.format_context(results)
        entries = []
        for r in results:
            entries.append({
                "document": r.get("document", ""),
                "source": r.get("retrieval_source", "unknown"),
                "dtc_code": r.get("metadata", {}).get("dtc_code", ""),
                "distance": r.get("distance", 0),
            })

        return {
            "mode": "real_rag",
            "formatted_context": context,
            "entries": entries,
            "dtc_candidates": [e.get("dtc_code") for e in entries if e.get("dtc_code")],
        }
    except Exception:
        return None


def _get_vehicle_info(make: str, model: str) -> dict:
    """Get vehicle-specific common issues."""
    kb = _load_fallback_kb()

    key_patterns = [
        f"VEHICLE:{make.lower()}:{model.lower()}",
        f"VEHICLE:{make.lower()}:{model.lower().replace(' ', '')}",
    ]

    for pattern in key_patterns:
        if pattern in kb:
            return kb[pattern]

    for key, entry in kb.items():
        if key.startswith("VEHICLE:"):
            parts = key.split(":")
            if len(parts) >= 2 and parts[1] == make.lower():
                return entry

    return {}


def _fallback_search(fault_label: str, dtc_code: str, vehicle_make: str = "", vehicle_model: str = ""):
    kb = _load_fallback_kb()
    results = []
    matched_codes = []

    if dtc_code and dtc_code.upper() in kb:
        entry = kb[dtc_code.upper()]
        if not entry.get("dtc_code"):
            entry["dtc_code"] = dtc_code.upper()
        results.append(entry)
        matched_codes.append(dtc_code.upper())

    fault_lower = fault_label.lower().replace("_", " ")
    for code, entry in kb.items():
        if code in matched_codes or code.startswith("CATEGORY::") or code.startswith("VEHICLE:"):
            continue

        title_lower = entry.get("title", "").lower()
        symptoms_lower = " ".join(entry.get("symptoms", [])).lower()
        desc_lower = entry.get("description", "").lower()
        full_text = f"{title_lower} {symptoms_lower} {desc_lower}"

        fault_words = fault_lower.split()
        matches = sum(1 for word in fault_words if word in full_text)

        if fault_lower in title_lower or fault_lower in symptoms_lower:
            results.append(entry)
            matched_codes.append(code)
        elif matches >= 2:
            results.append(entry)
            matched_codes.append(code)

    if not results:
        for code, entry in kb.items():
            if code.startswith("CATEGORY::"):
                category = code.replace("CATEGORY::", "").replace("_", " ")
                if any(word in fault_lower for word in category.split()):
                    results.append(entry)
                    matched_codes.append(code)

    vehicle_info = {}
    if vehicle_make:
        vehicle_info = _get_vehicle_info(vehicle_make, vehicle_model)

    context_parts = []
    for i, entry in enumerate(results[:5]):
        part = f"[Source {i+1}] {entry.get('title', 'Unknown')}\n"
        if entry.get("description"):
            part += f"Description: {entry['description'][:200]}\n"
        if entry.get("symptoms"):
            part += f"Symptoms: {', '.join(entry['symptoms'])}\n"
        if entry.get("causes"):
            part += f"Causes: {', '.join(entry['causes'])}\n"
        if entry.get("repairs"):
            part += f"Repairs: {', '.join(entry['repairs'])}\n"
        context_parts.append(part)

    if vehicle_info:
        vf = f"\n[Vehicle-Specific Info] {vehicle_info.get('title', '')}\n"
        if vehicle_info.get("common_faults"):
            vf += "Common Issues:\n"
            for fault in vehicle_info["common_faults"][:3]:
                vf += f"  - {fault.get('issue', '')} ({fault.get('years', '')}): {fault.get('cause', '')} -> {fault.get('fix', '')}\n"
        if vehicle_info.get("common_dtcs"):
            vf += f"Common DTCs: {', '.join(vehicle_info['common_dtcs'][:5])}\n"
        context_parts.append(vf)

    return {
        "mode": "fallback",
        "formatted_context": "\n".join(context_parts),
        "entries": results[:5],
        "dtc_candidates": matched_codes[:5],
        "vehicle_info": vehicle_info,
    }


@tool
def search_knowledge_base(fault_label: str, dtc_code: str = "", vehicle_make: str = "", vehicle_model: str = "") -> str:
    """Search the OBD knowledge base for information about a fault.
    Use this when you need more context about a candidate fault to understand
    its symptoms, causes, and recommended repairs. Optionally provide vehicle
    make/model to get vehicle-specific common issues.

    Args:
        fault_label: The fault label to search for (e.g., 'engine_misfire', 'battery_fault')
        dtc_code: Optional DTC code to search for specifically (e.g., 'P0301')
        vehicle_make: Optional vehicle make (e.g., 'Toyota')
        vehicle_model: Optional vehicle model (e.g., 'Corolla')

    Returns:
        JSON string with knowledge base results including context, DTC candidates, and entries
    """
    result = _try_real_rag(fault_label, dtc_code or None, RAG_REPO_PATH)
    if result is None:
        result = _fallback_search(
            fault_label,
            dtc_code or None,
            vehicle_make or "",
            vehicle_model or "",
        )

    return json.dumps(result, ensure_ascii=False, indent=2)
