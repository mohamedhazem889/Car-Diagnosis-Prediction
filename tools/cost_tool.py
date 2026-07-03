import json
from pathlib import Path
from langchain.tools import tool

_lifecycle_cache = None


def _load_lifecycle() -> dict:
    global _lifecycle_cache
    if _lifecycle_cache is not None:
        return _lifecycle_cache

    lifecycle_path = Path(__file__).parent.parent / "rag" / "data" / "component_lifecycle.json"
    if lifecycle_path.exists():
        with open(lifecycle_path, "r", encoding="utf-8") as f:
            _lifecycle_cache = json.load(f)
            return _lifecycle_cache

    _lifecycle_cache = {}
    return _lifecycle_cache


def estimate_repair_cost(component: str, action: str = "replace") -> dict:
    """Estimate repair/replacement cost for a component."""
    lifecycle = _load_lifecycle()

    comp = lifecycle.get(component.lower().replace(" ", "_"))
    if not comp:
        return {"error": f"Component '{component}' not found in database"}

    pricing = comp.get("pricing", {})

    parts_oem = pricing.get("parts_oem", {})
    parts_aftermarket = pricing.get("parts_aftermarket", {})
    labor_hours = pricing.get("labor_hours", {})
    labor_rate = pricing.get("labor_rate", {})
    total_estimate = pricing.get("total_estimate", {})

    labor_min = labor_hours.get("min", 1) * labor_rate.get("min", 70)
    labor_max = labor_hours.get("max", 2) * labor_rate.get("max", 130)

    if action == "repair" and comp.get("repairable", False):
        total_min = total_estimate.get("min", 0) * 0.6
        total_max = total_estimate.get("max", 0) * 0.8
    else:
        total_min = total_estimate.get("min", 0)
        total_max = total_estimate.get("max", 0)

    return {
        "component": component,
        "action": action,
        "repairable": comp.get("repairable", False),
        "parts_oem": {
            "min": parts_oem.get("min", 0),
            "max": parts_oem.get("max", 0),
            "currency": "USD",
        },
        "parts_aftermarket": {
            "min": parts_aftermarket.get("min", 0),
            "max": parts_aftermarket.get("max", 0),
            "currency": "USD",
        },
        "labor": {
            "hours_min": labor_hours.get("min", 0),
            "hours_max": labor_hours.get("max", 0),
            "cost_min": round(labor_min),
            "cost_max": round(labor_max),
            "currency": "USD",
        },
        "total_estimate": {
            "min": round(total_min),
            "max": round(total_max),
            "currency": "USD",
        },
        "ignore_consequence": comp.get("ignore_consequence", ""),
        "can_drive": comp.get("can_drive", True),
        "drive_caution": comp.get("drive_caution", ""),
    }


@tool
def estimate_cost(component: str, action: str = "replace") -> str:
    """Estimate repair/replacement cost for a component.
    Use this to give the driver a cost estimate for the repair.

    Args:
        component: Component name (e.g., 'brake_pads', 'battery', 'spark_plugs')
        action: 'repair' or 'replace' (default: 'replace')

    Returns:
        JSON string with cost breakdown (parts, labor, total)
    """
    result = estimate_repair_cost(component, action)
    return json.dumps(result, ensure_ascii=False, indent=2)
